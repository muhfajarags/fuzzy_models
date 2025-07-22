# 🏨 Hotel Search API - Bali Region

API ini memungkinkan pengguna untuk melakukan pencarian hotel berdasarkan nama atau wilayah administratif (desa, kecamatan, kabupaten/kota, provinsi) di wilayah Bali. Data diperoleh dari Overpass API dan diproses bersama shapefile wilayah Bali.

## 🚀 Cara Menjalankan

1. **Pastikan dependensi sudah terinstal**

   ```bash
   pip install -r requirements.txt
   ```

2. **Jalankan Elasticsearch**
   Pastikan Elasticsearch sudah berjalan di `http://localhost:9200`. Gunakan `docker-compose.yml` untuk menjalankannya:

   ```bash
   docker-compose up -d
   ```

3. **ETL Pipeline**
   Jalankan pipeline ETL untuk mengunduh, memproses, dan mengindeks data ke Elasticsearch:

   ```bash
   python app.py
   ```

4. **Jalankan API**
   Jalankan FastAPI:

   ```bash
   python api.py
   ```

   API akan tersedia di `http://localhost:8000`

---

## 📌 Endpoint

### `GET /hotel?query=NamaHotel`

* **Deskripsi**: Cari hotel berdasarkan nama, dengan dukungan fuzzy match.
* **Contoh**:

  ```
  /hotel?query=Kayana
  ```

### `GET /autocomplete?query=NamaWilayah`

* **Deskripsi**: Autocomplete wilayah berdasarkan nama desa, kecamatan, kab/kota, atau provinsi.
* **Contoh**:

  ```
  /autocomplete?query=Ubud
  ```

### `GET /hotelbyregion?desa=...&kecamatan=...&kab_kota=...&provinsi=...`

* **Deskripsi**: Ambil daftar hotel berdasarkan parameter administratif.

### `GET /searchbyregion?query=...`

* **Deskripsi**: Kombinasi autocomplete dan pencarian hotel dalam 1 endpoint.
* **Contoh**:

  ```
  /searchbyregion?query=Kuta
  ```

---

## ⚠️ Catatan Penting

> 🔧 **Fitur pencarian berdasarkan landmark (objek wisata tertentu)** masih dalam tahap **pengembangan** karena terdapat bug pada pemetaan landmark ke hotel terdekat.

---

## 🗂 Struktur Indeks Elasticsearch

### 🏨 Indeks `hotels`

```json
{
  "hotels": {
    "mappings": {
      "properties": {
        "center": {
          "properties": {
            "lat": { "type": "float" },
            "lon": { "type": "float" }
          }
        },
        "geometry": {
          "properties": {
            "coordinates": { "type": "float" },
            "type": {
              "type": "text",
              "fields": {
                "keyword": { "type": "keyword", "ignore_above": 256 }
              }
            }
          }
        },
        "name": {
          "type": "text",
          "fields": {
            "keyword": { "type": "keyword", "ignore_above": 256 }
          }
        },
        "tourism": {
          "type": "text",
          "fields": {
            "keyword": { "type": "keyword", "ignore_above": 256 }
          }
        },
        "type": {
          "type": "text",
          "fields": {
            "keyword": { "type": "keyword", "ignore_above": 256 }
          }
        }
      }
    }
  }
}
```

### 🌍 Indeks `regions`

```json
{
  "regions": {
    "mappings": {
      "properties": {
        "desa": {
          "type": "text",
          "fields": {
            "keyword": { "type": "keyword", "ignore_above": 256 }
          }
        },
        "geometry": {
          "properties": {
            "coordinates": { "type": "float" },
            "type": {
              "type": "text",
              "fields": {
                "keyword": { "type": "keyword", "ignore_above": 256 }
              }
            }
          }
        },
        "hotel_ids": { "type": "long" },
        "kab_kota": {
          "type": "text",
          "fields": {
            "keyword": { "type": "keyword", "ignore_above": 256 }
          }
        },
        "kecamatan": {
          "type": "text",
          "fields": {
            "keyword": { "type": "keyword", "ignore_above": 256 }
          }
        },
        "provinsi": {
          "type": "text",
          "fields": {
            "keyword": { "type": "keyword", "ignore_above": 256 }
          }
        },
        "type": {
          "type": "text",
          "fields": {
            "keyword": { "type": "keyword", "ignore_above": 256 }
          }
        }
      }
    }
  }
}
