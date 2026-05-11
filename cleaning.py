import pandas as pd
import geopandas as gpd
from pathlib import Path
import requests

def impute(location):
  df = pd.read_csv(f"{location}.csv")
  
  nta_url = (
      "https://services5.arcgis.com/GfwWNkhOj9bNBqoJ/arcgis/rest/services/"
      "NYC_Neighborhood_Tabulation_Areas_2010/FeatureServer/0/query"
      "?where=1%3D1"
      "&outFields=BoroCode,BoroName,NTACode,NTAName"
      "&returnGeometry=true"
      "&outSR=4326"
      "&f=geojson"
  )
  
  nta = gpd.read_file(nta_url)
  nta = nta[["BoroCode", "NTACode", "geometry"]].to_crs("EPSG:4326")
  
  
  def add_spatial_codes(df, lon_col, lat_col, prefix, predicate="within"):
      out = df.copy()
      out["_row_id"] = range(len(out))
  
      points = gpd.GeoDataFrame(
          out[["_row_id", lon_col, lat_col]].copy(),
          geometry=gpd.points_from_xy(out[lon_col], out[lat_col]),
          crs="EPSG:4326"
      )
  
      joined = gpd.sjoin(
          points,
          nta,
          how="left",
          predicate=predicate
      )
  
      # In case one point matches multiple polygons, keep one match per original row.
      # This prevents the length mismatch error.
      joined = (
          joined
          .sort_values("_row_id")
          .drop_duplicates(subset="_row_id", keep="first")
          .set_index("_row_id")
      )
  
      out[f"{prefix}_BoroCode"] = out["_row_id"].map(joined["BoroCode"])
      out[f"{prefix}_NTACode"] = out["_row_id"].map(joined["NTACode"])
  
      out = out.drop(columns="_row_id")
      return out
  
  
  df = add_spatial_codes(
      df,
      "pickup_longitude",
      "pickup_latitude",
      "pickup",
      predicate="within"
  )
  
  df = add_spatial_codes(
      df,
      "dropoff_longitude",
      "dropoff_latitude",
      "dropoff",
      predicate="within"
  )
  
  df["pair"] = (
      df["pickup_NTACode"].astype(str)
      + "-"
      + df["dropoff_NTACode"].astype(str)
  )
  
  df["length_time"] = np.minimum(df["length_time"], 86400 - df["length_time"])
  
  
  df.to_csv(f"{location}_imputed.csv", index=False)

impute('train')
impute('test')
