from RADAR_config import RADARConfig
from MetaData import MetaData

def main():
    cfg = RADARConfig()
    print("RADAR configuration done")
    cfg.summary()

    metadata = MetaData(cfg)

    metadata.summary()
    metadata.to_json("metadata_#1.json")
    metadata.validate()

if __name__ == "__main__":
    main()