import requests
from bs4 import BeautifulSoup
import re
from urllib.parse import urljoin
import os
from concurrent.futures import ThreadPoolExecutor
import threading
import logging
from pathlib import Path

logging.basicConfig(
    filename='download_log.txt',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def setup_output_folders(num_folders=5):
    """Create output folders if they don't exist."""
    for i in range(1, num_folders + 1):
        folder = f'output{i}'
        os.makedirs(folder, exist_ok=True)
    return [f'output{i}' for i in range(1, num_folders + 1)]

def download_file(url, folder):
    """Download a single file and save it to the specified folder."""
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        filename = os.path.basename(url)
        output_path = os.path.join(folder, filename)
        
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        logging.info(f"Successfully downloaded {filename} to {folder}")
        return True
    except Exception as e:
        logging.error(f"Failed to download {url}: {str(e)}")
        return False

def process_batch(batch_urls, folder, batch_number):
    """Process a batch of URLs in a single thread."""
    success_count = 0
    for url in batch_urls:
        if download_file(url, folder):
            success_count += 1
    logging.info(f"Batch {batch_number} completed: {success_count} files downloaded to {folder}")

def get_highest_level_zip_urls(base_url):
    """Retrieve the highest level zip file URLs for each country."""
    response = requests.get(base_url)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, 'html.parser')
    links = soup.find_all('a')

    zip_files = {}

    for link in links:
        href = link.get('href')
        if href and href.endswith('.json.zip'):
            match = re.match(r'gadm41_([A-Z]{3})_(\d+)\.json\.zip', href)
            if match:
                country_code = match.group(1)
                level = int(match.group(2))
                if (country_code not in zip_files) or (level > zip_files[country_code][0]):
                    zip_files[country_code] = (level, href)

    full_urls = [urljoin(base_url, info[1]) for info in zip_files.values()]
    logging.info(f"Found {len(full_urls)} input URLs")
    return full_urls

def download_and_process_urls(base_url):
    """Download and process URLs in parallel with a thread pool."""
    urls = get_highest_level_zip_urls(base_url)
    output_folders = setup_output_folders()

    with ThreadPoolExecutor(max_workers=48) as executor: 
        futures = []
        for i, url in enumerate(urls):
            folder_index = i % len(output_folders)
            folder = output_folders[folder_index]
            futures.append(executor.submit(download_file, url, folder))

        for future in futures:
            future.result() 

    total_files = 0
    for folder in output_folders:
        folder_files = len([f for f in os.listdir(folder) if f.endswith('.json.zip')])
        total_files += folder_files
        logging.info(f"Folder {folder} contains {folder_files} files")

    logging.info(f"Total output files: {total_files}")

if __name__ == "__main__":
    base_url = 'https://geodata.ucdavis.edu/gadm/gadm4.1/json/'
    # Panggil fungsi yang sudah menggunakan ThreadPoolExecutor secara internal
    download_and_process_urls(base_url)