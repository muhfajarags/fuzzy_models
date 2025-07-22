import requests
from bs4 import BeautifulSoup
import re
from urllib.parse import urljoin

def get_highest_level_zip_urls(base_url):
    response = requests.get(base_url)
    response.raise_for_status()  # Pastikan permintaan berhasil

    soup = BeautifulSoup(response.text, 'html.parser')
    links = soup.find_all('a')

    zip_files = {}

    for link in links:
        href = link.get('href')
        if href and href.endswith('.json.zip'):
            # Ekstrak kode negara dan level dari nama file
            match = re.match(r'gadm41_([A-Z]{3})_(\d+)\.json\.zip', href)
            if match:
                country_code = match.group(1)
                level = int(match.group(2))
                # Simpan jika level lebih tinggi atau belum ada
                if (country_code not in zip_files) or (level > zip_files[country_code][0]):
                    zip_files[country_code] = (level, href)

    # Bangun URL lengkap
    full_urls = [urljoin(base_url, info[1]) for info in zip_files.values()]
    return full_urls

# Jalankan fungsi dan cetak hasil
base_url = 'https://geodata.ucdavis.edu/gadm/gadm4.1/json/'
highest_level_zip_urls = get_highest_level_zip_urls(base_url)
print(highest_level_zip_urls)
