import requests
import geopandas as gpd
import pandas as pd
import json
from shapely.geometry import Point, mapping
import logging
from datetime import datetime
from elasticsearch import Elasticsearch, helpers
import gdown
import zipfile
import os
from io import BytesIO

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('etl_pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

logger.info("Starting ETL pipeline for hotel data processing")

# Extract: Fetch shapefile from Google Drive and hotel data from Overpass API
def extract_data():
    # Download and extract shapefile from Google Drive
    url = 'https://drive.google.com/uc?id=1f2f4yWlsfOUz2Qt96wV4ZQofCKHvqi6n'
    output_zip = 'downloaded_file.zip'
    try:
        gdown.download(url, output_zip, quiet=False)
        with zipfile.ZipFile(output_zip, 'r') as zip_ref:
            zip_ref.extractall('new_shp_file')
        os.remove(output_zip)
        logger.info("Shapefile downloaded and extracted from Google Drive")
    except Exception as e:
        logger.error(f"Error downloading/extracting shapefile: {e}")
        raise

    # Fetch hotel data from Overpass API
    overpass_url = "https://overpass-api.de/api/interpreter"
    overpass_query = """
    [out:json][timeout:250];
    area["ISO3166-2"="ID-BA"]->.bali;
    (
      node["tourism"~"hotel|motel|guest_house|hostel|chalet|resort|apartment"]["name"](area.bali);
    );
    out;
    """
    try:
        response = requests.post(overpass_url, data={"data": overpass_query})
        response.raise_for_status()
        hotel_data = response.json()
        hotel_elements = hotel_data.get("elements", [])
        logger.info(f"Hotel data extracted with {len(hotel_elements)} records")
        return hotel_elements
    except requests.RequestException as e:
        logger.error(f"Error extracting data from Overpass API: {e}")
        raise

# Transform: Process shapefile and hotel data
def transform_data(hotel_elements):
    # Load shapefile
    try:
        gdf = gpd.read_file("new_shp_file/new_shp_file/bali.shp")
        logger.info(f"Loaded shapefile with {len(gdf)} records")
    except Exception as e:
        logger.error(f"Error loading shapefile: {e}")
        raise

    # Convert hotel data to GeoDataFrame
    try:
        hotels = pd.DataFrame(hotel_elements)
        hotels['lat'] = hotels.get('lat', pd.Series([None]*len(hotels)))
        hotels['lon'] = hotels.get('lon', pd.Series([None]*len(hotels)))
        hotels['name'] = hotels['tags'].apply(lambda x: x.get('name', 'Unknown') if isinstance(x, dict) else 'Unknown')
        hotels['tourism'] = hotels['tags'].apply(lambda x: x.get('tourism', 'Unknown') if isinstance(x, dict) else 'Unknown')
        hotels = hotels.dropna(subset=['lat', 'lon'])
        hotels = hotels[hotels['lat'].apply(lambda x: isinstance(x, (int, float))) & hotels['lon'].apply(lambda x: isinstance(x, (int, float)))]
        hotels['geometry'] = hotels.apply(lambda row: Point(row['lon'], row['lat']), axis=1)
        hotel_gdf = gpd.GeoDataFrame(hotels, geometry='geometry', crs=gdf.crs)
        logger.info(f"Hotel GeoDataFrame created with {len(hotel_gdf)} records")
    except Exception as e:
        logger.error(f"Error converting hotel data: {e}")
        raise

    # Initialize and count hotels in each region
    gdf['HOTEL_IN_DESA_COUNT'] = 0
    gdf['HOTEL_IN_PROVINSI_COUNT'] = 0
    gdf['HOTEL_IN_KOTA_COUNT'] = 0
    gdf['HOTEL_IN_KECAMATAN_COUNT'] = 0
    gdf['HOTEL_IN_DESA_ID'] = [[] for _ in range(len(gdf))]
    gdf['HOTEL_IN_KOTA_ID'] = [[] for _ in range(len(gdf))]
    gdf['HOTEL_IN_KECAMATAN_ID'] = [[] for _ in range(len(gdf))]
    gdf['TYPE'] = 'region'

    try:
        joined_gdf = gpd.sjoin(hotel_gdf, gdf, how='left', predicate='within')
        
        # Count hotels and collect hotel IDs for each DESA
        desa_counts = joined_gdf.groupby('index_right').size()
        gdf.loc[desa_counts.index, 'HOTEL_IN_DESA_COUNT'] = desa_counts.values
        
        # Collect hotel IDs for each DESA
        desa_hotel_ids = joined_gdf.groupby('index_right')['id'].apply(list)
        gdf.loc[desa_hotel_ids.index, 'HOTEL_IN_DESA_ID'] = desa_hotel_ids.values
        
        # Aggregate counts and IDs for higher administrative levels
        gdf['HOTEL_IN_PROVINSI_COUNT'] = gdf['PROVINSI'].map(gdf.groupby('PROVINSI')['HOTEL_IN_DESA_COUNT'].sum())
        gdf['HOTEL_IN_KOTA_COUNT'] = gdf['KAB_KOTA'].map(gdf.groupby('KAB_KOTA')['HOTEL_IN_DESA_COUNT'].sum())
        gdf['HOTEL_IN_KECAMATAN_COUNT'] = gdf['KECAMATAN'].map(gdf.groupby('KECAMATAN')['HOTEL_IN_DESA_COUNT'].sum())
        
        # Aggregate hotel IDs for higher administrative levels
        kota_hotel_ids = joined_gdf.groupby('KAB_KOTA')['id'].apply(list)
        gdf['HOTEL_IN_KOTA_ID'] = gdf['KAB_KOTA'].map(kota_hotel_ids)
        
        kecamatan_hotel_ids = joined_gdf.groupby('KECAMATAN')['id'].apply(list)
        gdf['HOTEL_IN_KECAMATAN_ID'] = gdf['KECAMATAN'].map(kecamatan_hotel_ids)
        
        logger.info("Hotel counts and IDs per region calculated")
    except Exception as e:
        logger.error(f"Error during spatial join/counting: {e}")
        raise

    # Prepare region data
    region_gdf = gdf[['OBJECT_ID', 'TYPE', 'DESA', 'HOTEL_IN_DESA_COUNT', 'HOTEL_IN_DESA_ID',
                      'PROVINSI', 'HOTEL_IN_PROVINSI_COUNT', 
                      'KAB_KOTA', 'HOTEL_IN_KOTA_COUNT', 'HOTEL_IN_KOTA_ID',
                      'KECAMATAN', 'HOTEL_IN_KECAMATAN_COUNT', 'HOTEL_IN_KECAMATAN_ID', 'geometry']]

    # Prepare hotel data
    hotel_gdf['TYPE'] = 'hotel'
    hotel_gdf['OBJECT_ID'] = hotel_gdf['id']
    hotel_gdf['center'] = hotel_gdf.apply(lambda row: {'lat': row['lat'], 'lon': row['lon']}, axis=1)
    hotel_output = hotel_gdf[['OBJECT_ID', 'TYPE', 'name', 'tourism', 'center', 'geometry']].rename(columns={'name': 'NAME', 'tourism': 'TOURISM'})

    # Convert GeoDataFrame rows to feature dicts
    def to_feature_dict(row):
        return {
            "type": "Feature",
            "properties": {key: row[key] for key in row.index if key != 'geometry'},
            "geometry": mapping(row['geometry']) if row['geometry'] else None
        }

    try:
        region_features = [to_feature_dict(row) for _, row in region_gdf.iterrows()]
        hotel_features = [to_feature_dict(row) for _, row in hotel_output.iterrows()]
        
        combined_json = {
            "region": region_features,
            "hotel": hotel_features
        }
        logger.info("Transformed data prepared in memory")
        return combined_json
    except Exception as e:
        logger.error(f"Error during transformation: {e}")
        raise

# Load: Index data to Elasticsearch
def load_to_elasticsearch(data):
    try:
        es = Elasticsearch("http://localhost:9200")
        logger.info("Connected to Elasticsearch")
    except Exception as e:
        logger.error(f"Error connecting to Elasticsearch: {e}")
        raise

    def prepare_bulk_data(data):
        actions = []
        
        # Index regions
        for region in data["region"]:
            action = {
                "_index": "regions",
                "_id": region["properties"]["OBJECT_ID"],
                "_source": {
                    "type": region["properties"]["TYPE"],
                    "desa": region["properties"]["DESA"],
                    "provinsi": region["properties"]["PROVINSI"],
                    "kab_kota": region["properties"]["KAB_KOTA"],
                    "kecamatan": region["properties"]["KECAMATAN"],
                    "hotel_ids": region["properties"]["HOTEL_IN_DESA_ID"],
                    "geometry": region["geometry"]
                }
            }
            actions.append(action)
        
        # Index hotels
        for hotel in data["hotel"]:
            action = {
                "_index": "hotels",
                "_id": hotel["properties"]["OBJECT_ID"],
                "_source": {
                    "type": hotel["properties"]["TYPE"],
                    "name": hotel["properties"]["NAME"],
                    "tourism": hotel["properties"]["TOURISM"],
                    "center": hotel["properties"]["center"],
                    "geometry": hotel["geometry"]
                }
            }
            actions.append(action)
        
        return actions

    try:
        actions = prepare_bulk_data(data)
        helpers.bulk(es, actions)
        logger.info("Data successfully loaded to Elasticsearch")
    except Exception as e:
        logger.error(f"Error loading data to Elasticsearch: {e}")
        raise

if __name__ == "__main__":
    hotel_elements = extract_data()
    combined_data = transform_data(hotel_elements)
    load_to_elasticsearch(combined_data)
    logger.info("ETL pipeline completed")