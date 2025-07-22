from elasticsearch import Elasticsearch
from fastapi import FastAPI, Query
from typing import List, Dict
from pydantic import BaseModel
import uvicorn

# Elasticsearch client setup
es = Elasticsearch("http://localhost:9200")

# FastAPI setup
app = FastAPI()

# Pydantic model for response
class HotelResponse(BaseModel):
    name: str
    address: Dict[str, str]

class AutocompleteResponse(BaseModel):
    display: str
    details: Dict[str, str]
    hotel_count: int

# Autocomplete endpoint with formatted output
@app.get("/autocomplete", response_model=List[AutocompleteResponse])
async def autocomplete_region(query: str = Query(..., min_length=1)):
    body = {
        "query": {
            "multi_match": {
                "query": query,
                "fields": ["desa^3", "kecamatan^2", "kab_kota^1.5", "provinsi"],
                "type": "bool_prefix",
                "fuzziness": "AUTO"
            }
        },
        "aggs": {
            "by_region": {
                "terms": {
                    "field": "desa.keyword"
                },
                "aggs": {
                    "hotel_count": {
                        "cardinality": {
                            "field": "hotel_ids"
                        }
                    }
                }
            }
        },
        "size": 10
    }
    response = es.search(index="regions", body=body)
    
    results = []
    for hit in response["hits"]["hits"]:
        source = hit["_source"]
        # Handle different search scenarios
        if query.lower() in source["desa"].lower():
            display = f"{source['desa']}, {source['kecamatan']}, {source['kab_kota']}, {source['provinsi']}"
            details = {
                "desa": source["desa"],
                "kecamatan": source["kecamatan"],
                "kab_kota": source["kab_kota"],
                "provinsi": source["provinsi"]
            }
        elif query.lower() in source["kecamatan"].lower():
            display = f"{source['kecamatan']}, {source['kab_kota']}, {source['provinsi']}"
            details = {
                "kecamatan": source["kecamatan"],
                "kab_kota": source["kab_kota"],
                "provinsi": source["provinsi"]
            }
        elif query.lower() in source["kab_kota"].lower():
            display = f"{source['kab_kota']}, {source['provinsi']}"
            details = {
                "kab_kota": source["kab_kota"],
                "provinsi": source["provinsi"]
            }
        else:  # provinsi
            display = source["provinsi"]
            details = {
                "provinsi": source["provinsi"]
            }
        
        # Get hotel count
        hotel_count = len(source.get("hotel_ids", []))
        
        results.append({
            "display": display,
            "details": details,
            "hotel_count": hotel_count
        })
    
    return results

# Hotel search by region endpoint (existing)
@app.get("/hotelbyregion", response_model=List[HotelResponse])
async def get_hotels_in_region(
    desa: str = Query(None),
    kecamatan: str = Query(None),
    kab_kota: str = Query(None),
    provinsi: str = Query(None)
):
    must_clauses = []
    if desa:
        must_clauses.append({"match": {"desa": desa}})
    if kecamatan:
        must_clauses.append({"match": {"kecamatan": kecamatan}})
    if kab_kota:
        must_clauses.append({"match": {"kab_kota": kab_kota}})
    if provinsi:
        must_clauses.append({"match": {"provinsi": provinsi}})
    
    if not must_clauses:
        return []
    
    region_query = {
        "query": {
            "bool": {
                "must": must_clauses
            }
        }
    }
    
    region_response = es.search(index="regions", body=region_query)
    if not region_response["hits"]["hits"]:
        return []
    
    hotel_ids = region_response["hits"]["hits"][0]["_source"]["hotel_ids"]
    
    hotel_query = {
        "query": {
            "terms": {
                "_id": hotel_ids
            }
        }
    }
    hotel_response = es.search(index="hotels", body=hotel_query)
    
    region = region_response["hits"]["hits"][0]["_source"]
    
    results = [
        {
            "name": hit["_source"]["name"],
            "address": {
                "desa": region["desa"],
                "kecamatan": region["kecamatan"],
                "kab_kota": region["kab_kota"],
                "provinsi": region["provinsi"]
            }
        }
        for hit in hotel_response["hits"]["hits"]
    ]
    
    return results

# New combined autocomplete + search by region endpoint
@app.get("/searchbyregion", response_model=Dict)
async def search_by_region(query: str = Query(..., min_length=1)):
    # First get autocomplete results
    autocomplete_body = {
        "query": {
            "multi_match": {
                "query": query,
                "fields": ["desa^3", "kecamatan^2", "kab_kota^1.5", "provinsi"],
                "type": "bool_prefix",
                "fuzziness": "AUTO"
            }
        },
        "size": 1
    }
    
    region_response = es.search(index="regions", body=autocomplete_body)
    if not region_response["hits"]["hits"]:
        return {"autocomplete": [], "hotels": []}
    
    region = region_response["hits"]["hits"][0]["_source"]
    
    # Format autocomplete response
    autocomplete_result = {
        "display": f"{region['desa']}, {region['kecamatan']}, {region['kab_kota']}, {region['provinsi']}",
        "details": {
            "desa": region["desa"],
            "kecamatan": region["kecamatan"],
            "kab_kota": region["kab_kota"],
            "provinsi": region["provinsi"]
        },
        "hotel_count": len(region.get("hotel_ids", []))
    }
    
    # Get hotels
    hotel_query = {
        "query": {
            "terms": {
                "_id": region.get("hotel_ids", [])
            }
        }
    }
    hotel_response = es.search(index="hotels", body=hotel_query)
    
    hotels = [
        {
            "name": hit["_source"]["name"],
            "address": {
                "desa": region["desa"],
                "kecamatan": region["kecamatan"],
                "kab_kota": region["kab_kota"],
                "provinsi": region["provinsi"]
            }
        }
        for hit in hotel_response["hits"]["hits"]
    ]
    
    return {
        "autocomplete": autocomplete_result,
        "hotels": hotels
    }

# New hotel search by name endpoint
@app.get("/hotel", response_model=List[HotelResponse])
async def search_hotel_by_name(query: str = Query(..., min_length=1)):
    # Autocomplete hotel name
    autocomplete_body = {
        "query": {
            "multi_match": {
                "query": query,
                "fields": ["name^2", "name.autocomplete"],
                "type": "bool_prefix",
                "fuzziness": "AUTO"
            }
        },
        "size": 10
    }
    
    hotel_response = es.search(index="hotels", body=autocomplete_body)
    if not hotel_response["hits"]["hits"]:
        return []
    
    # Get region info for each hotel
    results = []
    for hit in hotel_response["hits"]["hits"]:
        hotel = hit["_source"]
        # Find region for this hotel
        region_query = {
            "query": {
                "terms": {
                    "hotel_ids": [hit["_id"]]
                }
            }
        }
        region_response = es.search(index="regions", body=region_query)
        
        if region_response["hits"]["hits"]:
            region = region_response["hits"]["hits"][0]["_source"]
            results.append({
                "name": hotel["name"],
                "address": {
                    "desa": region["desa"],
                    "kecamatan": region["kecamatan"],
                    "kab_kota": region["kab_kota"],
                    "provinsi": region["provinsi"]
                }
            })
    
    return results

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)