from flask import Flask, request, jsonify
from elasticsearch import Elasticsearch, exceptions as es_exceptions
import logging

ES_HOSTS = ['http://localhost:9201']
ES_BASIC_AUTH = ('elastic', 'ROVozpHhLgdWBcKwy+=g')
ES_INDEX_NAME = "gadm_admin_boundaries"
REQUEST_TIMEOUT = 10

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

try:
    if ES_BASIC_AUTH[0] and ES_BASIC_AUTH[1]:
        es_client = Elasticsearch(
            ES_HOSTS,
            basic_auth=ES_BASIC_AUTH,
            request_timeout=REQUEST_TIMEOUT,
            retry_on_timeout=True,
            max_retries=3
        )
    else:
        es_client = Elasticsearch(
            ES_HOSTS,
            request_timeout=REQUEST_TIMEOUT,
            retry_on_timeout=True,
            max_retries=3
        )
    if not es_client.ping():
        logger.error("Gagal terhubung ke Elasticsearch. Pastikan Elasticsearch berjalan dan konfigurasi benar.")
        es_client = None
    else:
        logger.info(f"Berhasil terhubung ke Elasticsearch di {ES_HOSTS}")
except es_exceptions.ConnectionError as e:
    logger.error(f"Koneksi Elasticsearch gagal: {e}")
    es_client = None
except Exception as e:
    logger.error(f"Gagal menginisialisasi klien Elasticsearch: {e}")
    es_client = None

@app.route('/admin_area', methods=['GET'])
def admin_area():
    if not es_client:
        return jsonify({"error": "Koneksi ke database gagal. Silakan coba lagi nanti."}), 503

    try:
        lat_str = request.args.get('latitude')
        lon_str = request.args.get('longitude')

        if not lat_str or not lon_str:
            return jsonify({"error": "Parameter latitude dan longitude dibutuhkan"}), 400

        latitude = float(lat_str)
        longitude = float(lon_str)

        if not (-90 <= latitude <= 90):
            return jsonify({"error": "Latitude harus antara -90 dan 90"}), 400
        if not (-180 <= longitude <= 180):
            return jsonify({"error": "Longitude harus antara -180 dan 180"}), 400

    except ValueError:
        return jsonify({"error": "Latitude dan longitude harus berupa angka yang valid"}), 400
    except Exception as e:
        logger.error(f"Error validasi input: {e}")
        return jsonify({"error": "Input tidak valid"}), 400

    query_body = {
        "query": {
            "bool": {
                "filter": {
                    "geo_shape": {
                        "geometry": {
                            "shape": {
                                "type": "point",
                                "coordinates": [longitude, latitude]
                            },
                            "relation": "intersects"
                        }
                    }
                }
            }
        },
        "_source": ["NAME_HIERARCHY", "LOWEST_LEVEL_NAME", "COUNTRY"],
        "size": 1
    }

    try:
        logger.info(f"Mengirim query ke Elasticsearch: {query_body}")
        response = es_client.search(index=ES_INDEX_NAME, body=query_body)
        logger.info(f"Respons Elasticsearch: {response}")

        if response['hits']['total']['value'] > 0:
            full_name = response['hits']['hits'][0]['_source'].get('NAME_HIERARCHY')
            
            if not full_name:
                lowest_level_name = response['hits']['hits'][0]['_source'].get('LOWEST_LEVEL_NAME', 'N/A')
                country = response['hits']['hits'][0]['_source'].get('COUNTRY', 'N/A')
                full_name = f"{lowest_level_name}, {country}"

            return jsonify({"latitude": latitude, "longitude": longitude, "fullName": full_name})
        else:
            return jsonify({"message": "Tidak ada area administratif yang ditemukan untuk koordinat tersebut"}), 404

    except es_exceptions.NotFoundError:
        logger.warning(f"Indeks '{ES_INDEX_NAME}' tidak ditemukan.")
        return jsonify({"error": f"Indeks '{ES_INDEX_NAME}' tidak ditemukan. Pastikan data sudah di-load."}), 500
    except es_exceptions.ConnectionTimeout:
        logger.error("Koneksi ke Elasticsearch timeout.")
        return jsonify({"error": "Koneksi ke database timeout."}), 504
    except es_exceptions.TransportError as e:
        logger.error(f"Error transport Elasticsearch: {e}")
        return jsonify({"error": "Terjadi masalah saat menghubungi database."}), 500
    except Exception as e:
        logger.error(f"Terjadi error internal: {e}")
        return jsonify({"error": "Terjadi error internal pada server"}), 500

@app.route('/admin_area_name', methods=['GET'])
def admin_area_name():
    if not es_client:
        return jsonify({"error": "Koneksi ke database gagal. Silakan coba lagi nanti."}), 503

    try:
        lat_str = request.args.get('latitude')
        lon_str = request.args.get('longitude')

        if not lat_str or not lon_str:
            return jsonify({"error": "Parameter latitude dan longitude dibutuhkan"}), 400

        latitude = float(lat_str)
        longitude = float(lon_str)

        if not (-90 <= latitude <= 90):
            return jsonify({"error": "Latitude harus antara -90 dan 90"}), 400
        if not (-180 <= longitude <= 180):
            return jsonify({"error": "Longitude harus antara -180 dan 180"}), 400

    except ValueError:
        return jsonify({"error": "Latitude dan longitude harus berupa angka yang valid"}), 400
    except Exception as e:
        logger.error(f"Error validasi input: {e}")
        return jsonify({"error": "Input tidak valid"}), 400

    query_body = {
        "query": {
            "bool": {
                "filter": {
                    "geo_shape": {
                        "geometry": {
                            "shape": {
                                "type": "point",
                                "coordinates": [longitude, latitude]
                            },
                            "relation": "intersects"
                        }
                    }
                }
            }
        },
        "_source": ["LOWEST_LEVEL_NAME"],
        "size": 1
    }

    try:
        logger.info(f"Mengirim query ke Elasticsearch: {query_body}")
        response = es_client.search(index=ES_INDEX_NAME, body=query_body)
        logger.info(f"Respons Elasticsearch: {response}")

        if response['hits']['total']['value'] > 0:
            name = response['hits']['hits'][0]['_source'].get('LOWEST_LEVEL_NAME', 'N/A')
            return jsonify({"latitude": latitude, "longitude": longitude, "name": name})
        else:
            return jsonify({"message": "Tidak ada area administratif yang ditemukan untuk koordinat tersebut"}), 404

    except es_exceptions.NotFoundError:
        logger.warning(f"Indeks '{ES_INDEX_NAME}' tidak ditemukan.")
        return jsonify({"error": f"Indeks '{ES_INDEX_NAME}' tidak ditemukan. Pastikan data sudah di-load."}), 500
    except es_exceptions.ConnectionTimeout:
        logger.error("Koneksi ke Elasticsearch timeout.")
        return jsonify({"error": "Koneksi ke database timeout."}), 504
    except es_exceptions.TransportError as e:
        logger.error(f"Error transport Elasticsearch: {e}")
        return jsonify({"error": "Terjadi masalah saat menghubungi database."}), 500
    except Exception as e:
        logger.error(f"Terjadi error internal: {e}")
        return jsonify({"error": "Terjadi error internal pada server"}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)