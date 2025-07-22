from elasticsearch import Elasticsearch, ApiError, TransportError, ConnectionError
import json
import logging
import socket
import requests

# Konfigurasi logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Fungsi untuk memeriksa koneksi jaringan ke host
def check_network_connection(host, port):
    try:
        socket.create_connection((host, port), timeout=5)
        logger.info(f"Koneksi jaringan ke {host}:{port} berhasil")
        return True
    except socket.error as e:
        logger.error(f"Gagal terhubung ke {host}:{port}: {str(e)}")
        return False

# Fungsi untuk memeriksa status Elasticsearch
def check_elasticsearch_status(url):
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            logger.info(f"Elasticsearch berjalan di {url}: {response.json().get('version', {}).get('number')}")
            return True
        else:
            logger.error(f"Elasticsearch mengembalikan status tidak valid: {response.status_code}")
            return False
    except requests.RequestException as e:
        logger.error(f"Gagal memeriksa status Elasticsearch di {url}: {str(e)}")
        return False

# Konfigurasi koneksi Elasticsearch
try:
    es = Elasticsearch(
        ['http://localhost:9200'],
        basic_auth=('elastic', 'ROVozpHhLgdWBcKwy+=g'),
        request_timeout=10,
        retry_on_timeout=True,
        max_retries=3
    )
except Exception as e:
    logger.error(f"Gagal menginisialisasi koneksi Elasticsearch: {str(e)}")
    raise

# Nama indeks
index_name = "trv-app-search-geo"

# Fungsi untuk membuat indeks
def create_index():
    try:
        if not es.indices.exists(index=index_name):
            # Definisikan mapping untuk data lokasi
            mapping = {
                "mappings": {
                    "properties": {
                        "id": {"type": "keyword"},
                        "name": {"type": "text"},
                        "fullName": {"type": "text"},
                        "area": {"type": "geo_shape"}  # Untuk menyimpan koordinat MultiPolygon
                    }
                }
            }
            es.indices.create(index=index_name, body=mapping)
            logger.info(f"Indeks '{index_name}' berhasil dibuat")
        else:
            logger.info(f"Indeks '{index_name}' sudah ada")
    except ApiError as e:
        logger.error(f"Gagal membuat indeks '{index_name}': {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Gagal membuat indeks '{index_name}': Unexpected error - {str(e)}")
        raise

# Fungsi untuk membaca file JSON
def read_json_file(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
            logger.info(f"Berhasil membaca file {file_path}")
            return data
    except FileNotFoundError:
        logger.error(f"File {file_path} tidak ditemukan")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Gagal mendekode JSON dari {file_path}: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Gagal membaca file {file_path}: Unexpected error - {str(e)}")
        raise

# Fungsi untuk load data dari file JSON ke Elasticsearch
def load_data(file_path):
    data = read_json_file(file_path)
    features = data.get('features', [])
    for i, feature in enumerate(features):
        try:
            # Ekstrak properti dari GeoJSON
            properties = feature.get('properties', {})
            doc = {
                "id": properties.get('GID_2', f"afg-{i+1}"),  # Gunakan GID_2 sebagai ID
                "name": properties.get('NAME_2', ''),
                "fullName": f"{properties.get('NAME_2', '')}, {properties.get('COUNTRY', '')}",
                "area": feature.get('geometry', {})  # Simpan geometri sebagai geo_shape
            }
            response = es.index(index=index_name, id=doc['id'], document=doc)
            logger.info(f"Dokumen {doc['id']} berhasil diunggah: {response['result']}")
        except ApiError as e:
            logger.error(f"Gagal mengunggah dokumen {doc['id']}: ApiError - {str(e)}")
        except TransportError as e:
            logger.error(f"Gagal mengunggah dokumen {doc['id']}: TransportError - {str(e)}")
        except ConnectionError as e:
            logger.error(f"Gagal mengunggah dokumen {doc['id']}: ConnectionError - {str(e)}")
        except Exception as e:
            logger.error(f"Gagal mengunggah dokumen {doc['id']}: Unexpected error - {str(e)}")

# Eksekusi
if __name__ == "__main__":
    try:
        # Cek koneksi jaringan dan status Elasticsearch
        if check_network_connection("localhost", 9200):
            if check_elasticsearch_status("http://localhost:9200"):
                if es.ping():
                    logger.info("Berhasil terhubung ke Elasticsearch melalui klien")
                    create_index()
                    load_data("Afghanistan_level2.json")
                else:
                    logger.error("Gagal terhubung ke Elasticsearch: Tidak ada respons dari server")
            else:
                logger.error("Elasticsearch tidak tersedia di http://localhost:9200")
        else:
            logger.error("Tidak dapat terhubung ke host localhost:9200")
    except ConnectionError as e:
        logger.error(f"Gagal terhubung ke Elasticsearch: ConnectionError - {str(e)}")
    except TransportError as e:
        logger.error(f"Gagal terhubung ke Elasticsearch: TransportError - {str(e)}")
    except Exception as e:
        logger.error(f"Gagal terhubung ke Elasticsearch: Unexpected error - {str(e)}")