import requests
import json
import time

base_url = "http://localhost:8000"

def test_export_functionality():
    """Test the export API endpoints"""
    
    print("🧪 Testing Export API Functionality")
    print("=" * 50)
    
    # 1. Test getting available runs
    print("1. Getting available simulation runs...")
    response = requests.get(f"{base_url}/api/v1/export/available-runs?limit=5")
    print(f"Available runs: {response.status_code}")
    if response.status_code == 200:
        runs = response.json()["data"]["runs"]
        print(f"Found {len(runs)} runs")
        if runs:
            run_id = runs[0]["run_id"]
            print(f"Using run_id: {run_id}")
        else:
            print("No runs available for export testing")
            return
    else:
        print("No simulation data available for testing")
        return
    
    # 2. Test ML training data export
    print("\n2. Testing ML training data export...")
    response = requests.post(
        f"{base_url}/api/v1/export/ml-training-data",
        params={
            "data_type": "parameter_optimizer",
            "anonymize": True
        }
    )
    print(f"ML data export: {response.status_code}, {response.json()}")
    
    # 3. Test simulation export
    print("\n3. Testing simulation export...")
    response = requests.post(
        f"{base_url}/api/v1/export/simulation",
        params={
            "run_id": run_id,
            "format": "json",
            "include_frames": False,
            "anonymize": True
        }
    )
    print(f"Simulation export: {response.status_code}, {response.json()}")
    
    # 4. Test statistics export
    print("\n4. Testing statistics export...")
    response = requests.get(
        f"{base_url}/api/v1/export/statistics",
        params={"anonymize": True}
    )
    print(f"Statistics export: {response.status_code}")
    if response.status_code == 200:
        stats = response.json()["data"]["statistics"]
        print(f"Statistics: {json.dumps(stats, indent=2)}")
    
    print("\n✅ Export API testing completed")

if __name__ == "__main__":
    test_export_functionality()
