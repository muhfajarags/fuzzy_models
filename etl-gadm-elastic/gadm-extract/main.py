import requests
from bs4 import BeautifulSoup
import re
from urllib.parse import urljoin
import os
import shutil # Tetap ada untuk cleanup direktori utama jika diperlukan
import zipfile
import json # Masih digunakan untuk mapping ES, bukan untuk memuat GeoJSON besar
import logging
from concurrent.futures import ThreadPoolExecutor
import time
import io # Untuk pemrosesan in-memory

# Pustaka baru untuk streaming JSON
import ijson

from elasticsearch import Elasticsearch, ApiError, TransportError, ConnectionError
from elasticsearch.helpers import bulk

# --- Konfigurasi ---
BASE_URL = 'https://geodata.ucdavis.edu/gadm/gadm4.1/json/'
# DOWNLOAD_DIR tidak lagi digunakan untuk menyimpan file zip individual dalam alur utama,
# tetapi direktori mungkin masih dibuat jika diperlukan untuk keperluan lain atau fallback.
# Untuk alur yang sepenuhnya dioptimalkan, file zip diproses di memori.
DOWNLOAD_DIR = 'gadm_data_download_optimized'
MAX_PROCESSING_WORKERS = 5  # Jumlah worker paralel untuk seluruh proses per file
ES_HOSTS = ['http://localhost:9201']
ES_BASIC_AUTH = ('elastic', 'ROVozpHhLgdWBcKwy+=g') # Ganti dengan kredensial Anda
ES_INDEX_NAME = "gadm_admin_boundaries_optimized"
ES_BATCH_SIZE = 1000
REQUEST_TIMEOUT = 60 # Timeout lebih panjang untuk operasi jaringan (download & ES bulk)
ES_BULK_TIMEOUT = 120 # Timeout spesifik untuk operasi bulk ES

# --- Pengaturan Logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(threadName)s - %(message)s', # Menambahkan threadName
    handlers=[
        logging.FileHandler("etl_optimized_log.txt"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- Fungsi Helper Elasticsearch (Tidak banyak berubah) ---
def get_elasticsearch_client():
    """Menginisialisasi dan mengembalikan klien Elasticsearch."""
    try:
        es_client = Elasticsearch(
            ES_HOSTS,
            basic_auth=ES_BASIC_AUTH if ES_BASIC_AUTH[0] and ES_BASIC_AUTH[1] else None,
            request_timeout=REQUEST_TIMEOUT,
            retry_on_timeout=True,
            max_retries=3
        )
        if not es_client.ping():
            logger.error("Gagal terhubung ke Elasticsearch. Ping gagal.")
            return None
        logger.info(f"Berhasil terhubung ke Elasticsearch di {ES_HOSTS}")
        return es_client
    except ConnectionError as e:
        logger.error(f"Elasticsearch ConnectionError: {e}")
    except TransportError as e:
        logger.error(f"Elasticsearch TransportError: {e}")
    except Exception as e:
        logger.error(f"Gagal menginisialisasi klien Elasticsearch: {e}")
    return None

def create_index_if_not_exists(es_client, index_name):
    """Membuat indeks Elasticsearch dengan mapping spesifik jika belum ada."""
    if not es_client:
        logger.error("Klien Elasticsearch tidak tersedia. Tidak dapat membuat indeks.")
        return False
    try:
        if not es_client.indices.exists(index=index_name):
            mapping = {
                "mappings": {
                    "properties": {
                        "UID": {"type": "keyword"},
                        "GID_0": {"type": "keyword"},
                        "COUNTRY": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
                        "ADMIN_LEVEL": {"type": "integer"},
                        "NAME_HIERARCHY": {"type": "text"},
                        "LOWEST_LEVEL_NAME": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
                        "geometry": {"type": "geo_shape"}
                        # Tambahkan field GADM lain sesuai kebutuhan
                    }
                }
            }
            # Menambahkan properti GID_x dan NAME_x secara dinamis ke mapping
            # Ini adalah pendekatan sederhana; untuk produksi, definisikan secara eksplisit jika memungkinkan
            for i in range(11): # GADM biasanya sampai level 5, tapi kita beri buffer
                mapping["mappings"]["properties"][f"GID_{i}"] = {"type": "keyword"}
                mapping["mappings"]["properties"][f"NAME_{i}"] = {"type": "text", "fields": {"keyword": {"type": "keyword"}}}
                mapping["mappings"]["properties"][f"TYPE_{i}"] = {"type": "text", "fields": {"keyword": {"type": "keyword"}}}
                mapping["mappings"]["properties"][f"ENGTYPE_{i}"] = {"type": "text", "fields": {"keyword": {"type": "keyword"}}}


            es_client.indices.create(index=index_name, body=mapping)
            logger.info(f"Indeks '{index_name}' berhasil dibuat dengan mapping.")
        else:
            logger.info(f"Indeks '{index_name}' sudah ada.")
        return True
    except ApiError as e:
        logger.error(f"Elasticsearch API Error saat membuat indeks '{index_name}': {e}")
    except Exception as e:
        logger.error(f"Error tak terduga saat membuat indeks '{index_name}': {e}")
    return False

# --- Fungsi Helper Download (Tidak banyak berubah, tapi tidak lagi jadi bottleneck) ---
def get_highest_level_zip_urls(base_url):
    """Mengambil URL file zip level tertinggi untuk setiap negara."""
    logger.info(f"Mengambil daftar negara dari {base_url}")
    try:
        response = requests.get(base_url, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        logger.error(f"Gagal mengambil daftar URL dari {base_url}: {e}")
        return []

    soup = BeautifulSoup(response.text, 'html.parser')
    links = soup.find_all('a')
    zip_files = {}

    file_pattern = re.compile(r'gadm41_([A-Z]{3})_(\d+)\.json\.zip')

    for link in links:
        href = link.get('href')
        if href and href.endswith('.json.zip'):
            match = file_pattern.match(href)
            if match:
                country_code = match.group(1)
                level = int(match.group(2))
                if country_code not in zip_files or level > zip_files[country_code][0]:
                    zip_files[country_code] = (level, href)

    if not zip_files:
        logger.warning(f"Tidak ada file zip yang cocok dengan pola di {base_url}")
        return []

    full_urls = [urljoin(base_url, info[1]) for info in zip_files.values()]
    logger.info(f"Ditemukan {len(full_urls)} URL file zip level tertinggi untuk diunduh.")
    return full_urls

# --- Fungsi Pemrosesan (Inti dari optimasi) ---
def parse_gadm_properties(properties):
    """
    Mem-parsing properti GADM untuk mengekstrak field yang relevan untuk Elasticsearch.
    Fungsi ini sebagian besar tetap sama.
    """
    doc = {}
    doc['UID'] = properties.get('UID')
    doc['GID_0'] = properties.get('GID_0')
    doc['COUNTRY'] = properties.get('COUNTRY')

    admin_level = -1
    name_parts = []
    
    for i in range(10, -1, -1):
        level_name_key = f'NAME_{i}'
        if properties.get(level_name_key):
            if admin_level == -1:
                doc['LOWEST_LEVEL_NAME'] = properties.get(level_name_key)
                admin_level = i
            name_parts.append(properties.get(level_name_key))
        elif i == 0 and properties.get('COUNTRY'):
             if admin_level == -1:
                doc['LOWEST_LEVEL_NAME'] = properties.get('COUNTRY')
                admin_level = 0
             name_parts.append(properties.get('COUNTRY'))

    if properties.get('COUNTRY') and properties.get('COUNTRY') not in name_parts:
        name_parts.append(properties.get('COUNTRY'))
    
    doc['ADMIN_LEVEL'] = admin_level
    doc['NAME_HIERARCHY'] = ", ".join(filter(None, reversed(name_parts)))

    for key, value in properties.items():
        if key.startswith(('GID_', 'NAME_', 'TYPE_', 'ENGTYPE_')):
            doc[key] = value
            
    if not doc.get('UID'):
        gid_parts = []
        # Coba buat UID dari GID_0, GID_1, ..., GID_admin_level
        # Ini lebih konsisten daripada menggunakan semua GID_x yang ada
        # karena beberapa level mungkin tidak ada GID-nya (misal GID_3 tidak ada jika levelnya hanya sampai 2)
        current_gid_level = 0
        while True:
            gid_key = f'GID_{current_gid_level}'
            if properties.get(gid_key):
                gid_parts.append(properties.get(gid_key))
                current_gid_level += 1
            else:
                # Jika GID_0 ada tapi GID_1 tidak, dan admin_level > 0, ini berarti level tersebut tidak punya GID
                # Kita berhenti di GID terakhir yang valid untuk UID
                break 
            if current_gid_level > admin_level and admin_level != -1: # Jangan melebihi admin_level yang terdeteksi
                break
        
        if gid_parts:
            doc['UID'] = "_".join(gid_parts)
        else:
            # Fallback absolut, kurang ideal, tapi memastikan UID ada
            # Menggunakan nama file dasar dari URL bisa lebih baik daripada time_ns jika tersedia
            # Namun, untuk sekarang kita pertahankan fallback waktu
            fallback_id_source = doc.get('COUNTRY', 'UNKNOWN_COUNTRY')
            doc['UID'] = f"{fallback_id_source}_{time.time_ns()}" # time_ns() sangat kecil kemungkinannya collision per file
            logger.warning(f"UID tidak ditemukan atau tidak dapat dibuat dari GID untuk fitur di {fallback_id_source}. Menggunakan fallback berbasis waktu: {doc['UID']}")
    return doc

def process_url_streamlined(url, es_client, index_name):
    """
    Fungsi worker yang menangani seluruh alur untuk satu URL:
    Unduh ke memori -> Unzip dari memori -> Parse JSON secara streaming -> Bulk load ke ES.
    """
    file_basename = os.path.basename(url)
    logger.info(f"Memulai pemrosesan streaming untuk: {file_basename}")
    actions_batch = []
    total_docs_processed_for_url = 0
    processed_features_count = 0

    try:
        # 1. Unduh konten zip ke memori
        logger.debug(f"Mengunduh {file_basename}...")
        response = requests.get(url, timeout=REQUEST_TIMEOUT) # Timeout untuk download
        response.raise_for_status() # Akan raise error untuk status HTTP 4xx/5xx
        zip_in_memory = io.BytesIO(response.content)
        logger.debug(f"{file_basename} berhasil diunduh ke memori.")

        # 2. Buka file zip dari memori dan temukan file JSON
        with zipfile.ZipFile(zip_in_memory, 'r') as zip_ref:
            json_filename_in_zip = None
            for name in zip_ref.namelist():
                if name.endswith('.json'):
                    json_filename_in_zip = name
                    break
            
            if not json_filename_in_zip:
                logger.error(f"Tidak ada file .json ditemukan di dalam zip dari {file_basename}")
                return 0 # Mengembalikan jumlah dokumen yang berhasil diproses

            logger.debug(f"Membuka {json_filename_in_zip} dari {file_basename} untuk streaming...")
            # 3. Buka file JSON dari zip (masih di memori) untuk streaming dengan ijson
            with zip_ref.open(json_filename_in_zip) as json_file_stream:
                # 'features.item' adalah path ke setiap objek dalam array 'features' di GeoJSON
                # ijson.items menghasilkan generator, jadi memori tetap rendah
                features_parser = ijson.items(json_file_stream, 'features.item')
                
                for feature_idx, feature in enumerate(features_parser):
                    processed_features_count += 1
                    try:
                        properties = feature.get('properties', {})
                        geometry = feature.get('geometry', {})

                        if not properties or not geometry:
                            logger.warning(f"Fitur #{feature_idx} di {file_basename} (file internal: {json_filename_in_zip}) kekurangan properti atau geometri. Dilewati.")
                            continue

                        doc_content = parse_gadm_properties(properties)
                        doc_content['geometry'] = geometry
                        
                        if not doc_content.get('UID'):
                            logger.error(f"Fitur #{feature_idx} di {file_basename} menghasilkan dokumen tanpa UID. Properti: {properties}. Dilewati.")
                            continue

                        action = {
                            "_index": index_name,
                            "_id": doc_content['UID'], # Gunakan UID yang diekstrak sebagai ID dokumen Elasticsearch
                            "_source": doc_content
                        }
                        actions_batch.append(action)

                        if len(actions_batch) >= ES_BATCH_SIZE:
                            logger.debug(f"Memuat batch {len(actions_batch)} dokumen dari {file_basename} ke Elasticsearch...")
                            success_count, errors = bulk(es_client, actions_batch, raise_on_error=False, request_timeout=ES_BULK_TIMEOUT)
                            total_docs_processed_for_url += success_count
                            if errors:
                                logger.error(f"Terjadi error saat bulk loading untuk {file_basename}: {len(errors)} error.")
                                for i, error_info in enumerate(errors[:min(5, len(errors))]): # Log beberapa error pertama
                                    logger.error(f"  Error detail {i+1}: {error_info}")
                            actions_batch = [] # Kosongkan batch

                    except ijson.JSONError as e: # Menangkap error parsing dari ijson
                        logger.error(f"Error parsing JSON pada fitur #{feature_idx} di {file_basename}: {e}. Dilewati.")
                        continue # Lanjut ke fitur berikutnya
                    except Exception as e:
                        logger.error(f"Error memproses fitur #{feature_idx} di {file_basename}: {e}. Properti: {properties}. Dilewati.")
                        continue # Lanjut ke fitur berikutnya

                # Muat sisa dokumen dalam batch terakhir
                if actions_batch:
                    logger.debug(f"Memuat batch terakhir {len(actions_batch)} dokumen dari {file_basename} ke Elasticsearch...")
                    success_count, errors = bulk(es_client, actions_batch, raise_on_error=False, request_timeout=ES_BULK_TIMEOUT)
                    total_docs_processed_for_url += success_count
                    if errors:
                        logger.error(f"Terjadi error saat bulk loading untuk batch terakhir dari {file_basename}: {len(errors)} error.")
                        for i, error_info in enumerate(errors[:min(5, len(errors))]):
                             logger.error(f"  Error detail {i+1}: {error_info}")
        
        logger.info(f"Selesai memproses {file_basename}. Total dokumen berhasil dimuat: {total_docs_processed_for_url} dari {processed_features_count} fitur yang diproses.")

    except requests.exceptions.RequestException as e:
        logger.error(f"Gagal mengunduh atau masalah jaringan untuk {file_basename}: {e}")
    except zipfile.BadZipFile:
        logger.error(f"Error: File zip buruk atau rusak untuk {file_basename}")
    except ijson.JSONError as e: # Menangkap error jika file JSON utama tidak valid
        logger.error(f"Error parsing JSON utama (struktur file) dari {file_basename}: {e}")
    except Exception as e:
        logger.error(f"Error tak terduga selama pemrosesan {file_basename}: {e}", exc_info=True)
    
    return total_docs_processed_for_url


# --- Eksekusi Utama ---
def main():
    start_time = time.time()
    logger.info("Memulai proses download data GADM dan pemuatan ke Elasticsearch (versi dioptimalkan).")

    # 0. Setup direktori (opsional jika semua in-memory, tapi bisa berguna untuk log/status)
    # Direktori ini tidak akan digunakan untuk menyimpan file zip atau json perantara.
    if not os.path.exists(DOWNLOAD_DIR):
        os.makedirs(DOWNLOAD_DIR, exist_ok=True)
        logger.info(f"Membuat direktori kerja: {DOWNLOAD_DIR} (tidak digunakan untuk file data sementara)")

    # 1. Inisialisasi Klien Elasticsearch
    es_client = get_elasticsearch_client()
    if not es_client:
        logger.error("Keluar karena kegagalan koneksi Elasticsearch.")
        return

    # 2. Buat Indeks Elasticsearch (jika belum ada)
    if not create_index_if_not_exists(es_client, ES_INDEX_NAME):
        logger.error(f"Keluar karena indeks '{ES_INDEX_NAME}' tidak dapat dibuat atau diverifikasi.")
        return

    # 3. Dapatkan daftar URL untuk diunduh
    zip_file_urls = get_highest_level_zip_urls(BASE_URL)
    if not zip_file_urls:
        logger.warning("Tidak ada URL yang ditemukan untuk diunduh. Keluar.")
        return
    
    logger.info(f"Akan memproses {len(zip_file_urls)} file menggunakan hingga {MAX_PROCESSING_WORKERS} worker paralel.")

    total_documents_loaded_all_files = 0
    successful_files = 0
    failed_files = 0

    # 4. Proses setiap URL secara paralel menggunakan ThreadPoolExecutor
    # Setiap worker akan menangani satu URL dari unduh hingga load ke ES
    with ThreadPoolExecutor(max_workers=MAX_PROCESSING_WORKERS, thread_name_prefix='GADMWorker') as executor:
        # Membuat future untuk setiap tugas pemrosesan URL
        future_to_url = {executor.submit(process_url_streamlined, url, es_client, ES_INDEX_NAME): url for url in zip_file_urls}
        
        for future in future_to_url:
            url = future_to_url[future]
            file_basename = os.path.basename(url)
            try:
                # future.result() akan menunggu worker selesai dan mengembalikan hasilnya (jumlah dokumen)
                # atau raise exception jika terjadi error di dalam worker
                docs_loaded_from_file = future.result() 
                if docs_loaded_from_file > 0 : # Anggap berhasil jika setidaknya 1 dok dimuat
                    total_documents_loaded_all_files += docs_loaded_from_file
                    successful_files +=1
                    logger.info(f"Worker untuk {file_basename} selesai, memuat {docs_loaded_from_file} dokumen.")
                elif docs_loaded_from_file == 0 and processed_features_count > 0 : # type: ignore # Jika ada fitur tapi tidak ada yang dimuat
                     logger.warning(f"Worker untuk {file_basename} selesai, tetapi tidak ada dokumen yang dimuat meskipun fitur diproses.")
                     failed_files +=1 # Atau kategori lain seperti "processed_with_no_valid_docs"
                else: # Tidak ada fitur atau error sebelum pemrosesan fitur
                    logger.warning(f"Worker untuk {file_basename} selesai tanpa memuat dokumen (kemungkinan error awal atau tidak ada fitur).")
                    failed_files +=1


            except Exception as exc:
                failed_files += 1
                logger.error(f'{file_basename} menghasilkan exception di tingkat worker: {exc}', exc_info=True)
    
    # 5. Cleanup akhir (opsional)
    # Karena kita tidak menyimpan file perantara, cleanup utama adalah direktori DOWNLOAD_DIR jika tidak diperlukan lagi.
    # Untuk sekarang, kita biarkan direktori tersebut.
    # Jika Anda ingin menghapusnya:
    # try:
    #     if os.path.exists(DOWNLOAD_DIR):
    #         shutil.rmtree(DOWNLOAD_DIR)
    #         logger.info(f"Membersihkan direktori kerja: {DOWNLOAD_DIR}")
    # except OSError as e:
    #     logger.warning(f"Error saat cleanup akhir direktori: {e}")

    end_time = time.time()
    total_time_taken = end_time - start_time
    logger.info("--- Ringkasan Proses ETL GADM ---")
    logger.info(f"Total file yang coba diproses: {len(zip_file_urls)}")
    logger.info(f"File yang berhasil diproses (setidaknya 1 dokumen dimuat): {successful_files}")
    logger.info(f"File yang gagal atau tidak memuat dokumen: {failed_files}")
    logger.info(f"Total dokumen yang berhasil dimuat ke Elasticsearch: {total_documents_loaded_all_files}")
    logger.info(f"Total waktu yang dibutuhkan: {total_time_taken:.2f} detik.")
    logger.info("Proses download data GADM dan pemuatan ke Elasticsearch (versi dioptimalkan) selesai.")

if __name__ == "__main__":
    main()
