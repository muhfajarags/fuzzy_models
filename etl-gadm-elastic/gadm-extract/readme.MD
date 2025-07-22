# GADM Data ETL to Elasticsearch by Muhfajarags
## Tampilan ETL GADM
![Workflow](workflow.png)

## Overview
This Python script (`main.py`) implements an optimized Extract, Transform, Load (ETL) pipeline to download GADM (Database of Global Administrative Areas) geospatial data, process it in-memory, and load it into an Elasticsearch cluster. The script is designed to handle large GeoJSON files efficiently by streaming data, minimizing disk usage, and leveraging parallel processing.

The script:
- Downloads GADM data (GeoJSON zipped files) from the UC Davis GADM website.
- Processes the data in-memory using streaming JSON parsing with `ijson`.
- Transforms the data into a format suitable for Elasticsearch with `geo_shape` fields.
- Indexes the processed data into Elasticsearch using bulk operations for efficiency.

## Features
- **In-Memory Processing**: Downloads and unzips files in-memory to avoid disk I/O bottlenecks.
- **Streaming JSON Parsing**: Uses `ijson` to parse large GeoJSON files incrementally, reducing memory usage.
- **Parallel Processing**: Utilizes `ThreadPoolExecutor` to process multiple files concurrently.
- **Robust Error Handling**: Includes comprehensive logging and error recovery for network issues, JSON parsing errors, and Elasticsearch failures.
- **Elasticsearch Integration**: Creates an index with appropriate mappings for geospatial data and supports bulk indexing.
- **Configurable Parameters**: Allows customization of Elasticsearch connection, batch sizes, timeouts, and worker threads.

## Requirements
- **Python**: Version 3.8 or higher
- **Dependencies**:
  ```bash
  pip install requests beautifulsoup4 ijson elasticsearch
  ```
- **Elasticsearch**: A running Elasticsearch instance (tested with Elasticsearch 8.x).
  - Ensure the Elasticsearch cluster is accessible at the configured `ES_HOSTS` (default: `http://localhost:9201`).
  - Update `ES_BASIC_AUTH` in the script with your Elasticsearch credentials.
- **Internet Connection**: Required to download GADM data from `https://geodata.ucdavis.edu/gadm/gadm4.1/json/`.

## Setup
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   Create a `requirements.txt` file with:
   ```
   requests
   beautifulsoup4
   ijson
   elasticsearch
   ```

2. **Configure Elasticsearch**:
   - Update the `ES_HOSTS` variable in `main.py` to point to your Elasticsearch instance.
   - Update the `ES_BASIC_AUTH` variable with your Elasticsearch username and password.
   - Optionally, adjust `ES_INDEX_NAME`, `ES_BATCH_SIZE`, `MAX_PROCESSING_WORKERS`, and timeout settings as needed.

3. **Directory Setup**:
   - The script creates a directory (`gadm_data_download_optimized`) for logging purposes, but no intermediate files are stored due to in-memory processing.

## Usage
1. Run the script:
   ```bash
   python main.py
   ```
2. The script will:
   - Connect to the Elasticsearch cluster.
   - Create an index (`gadm_admin_boundaries_optimized`) with appropriate mappings if it doesn't exist.
   - Scrape the GADM website for the highest-level GeoJSON zip file URLs for each country.
   - Process each file in parallel:
     - Download the zip file into memory.
     - Extract and parse the GeoJSON content using streaming.
     - Transform the data and load it into Elasticsearch in batches.
   - Log progress and errors to both the console and a file (`etl_optimized_log.txt`).
   - Provide a summary of the process, including the number of documents loaded and time taken.

## Configuration
Key configuration variables in `main.py`:
- `BASE_URL`: The GADM data source URL (`https://geodata.ucdavis.edu/gadm/gadm4.1/json/`).
- `DOWNLOAD_DIR`: Directory for logs (not used for storing data files).
- `MAX_PROCESSING_WORKERS`: Number of parallel threads for processing files (default: 5).
- `ES_HOSTS`: List of Elasticsearch host URLs.
- `ES_BASIC_AUTH`: Tuple of (username, password) for Elasticsearch authentication.
- `ES_INDEX_NAME`: Name of the Elasticsearch index (default: `gadm_admin_boundaries_optimized`).
- `ES_BATCH_SIZE`: Number of documents per bulk indexing operation (default: 1000).
- `REQUEST_TIMEOUT`: Timeout for network requests (default: 60 seconds).
- `ES_BULK_TIMEOUT`: Timeout for Elasticsearch bulk operations (default: 120 seconds).

## Logging
- Logs are written to both the console and `etl_optimized_log.txt`.
- Log format includes timestamp, log level, logger name, thread name, and message.
- Detailed error messages are captured for debugging network, parsing, or Elasticsearch issues.

## Notes
- **Performance**: The script is optimized for low memory usage and high throughput by avoiding disk writes and using streaming JSON parsing. Adjust `MAX_PROCESSING_WORKERS` based on your system's capabilities and network bandwidth.
- **Elasticsearch Mappings**: The script dynamically creates mappings for GADM fields (`GID_x`, `NAME_x`, `TYPE_x`, `ENGTYPE_x`) up to level 10, with `geo_shape` for geometry data.
- **Error Handling**: The script skips invalid features and logs errors without failing the entire process. Check the log file for details on any issues.
- **UID Generation**: Each document is assigned a unique `UID` based on GADM's `UID` field or constructed from `GID_x` fields. A fallback UID is generated using the country name and timestamp if necessary.

## Example Output
Upon completion, the script logs a summary:
```
--- Ringkasan Proses ETL GADM ---
Total file yang coba diproses: 249
File yang berhasil diproses (setidaknya 1 dokumen dimuat): 245
File yang gagal atau tidak memuat dokumen: 4
Total dokumen yang berhasil dimuat ke Elasticsearch: 123456
Total waktu yang dibutuhkan: 1234.56 detik.
```

## Troubleshooting
- **Elasticsearch Connection Issues**: Verify `ES_HOSTS` and `ES_BASIC_AUTH`. Ensure the Elasticsearch cluster is running and accessible.
- **Network Errors**: Check your internet connection and increase `REQUEST_TIMEOUT` if needed.
- **Memory Issues**: Reduce `MAX_PROCESSING_WORKERS` or `ES_BATCH_SIZE` if memory usage is too high.
- **Invalid JSON or Zip Files**: The script logs and skips invalid files. Check the log for specific errors.
- **Missing UID**: If a feature lacks a `UID`, the script generates one using `GID_x` fields or a fallback based on the country name and timestamp.
