# DOCKER: Finetune_FOMAML
- The docker image created from this would finetune the model with FOMAML architecture

## Example commands
- For building a docker image; should run it in this directory
```
gcloud builds submit --region=us-central1 --gcs-source-staging-dir="gs://shared-aif-bucket-867b/cloudbuild/nexus"
```
- For running a docker image; should run it in this directory
```
gcloud ai custom-jobs create \
  --region=us-central1 \
  --display-name=m356280_spikenet2_RnAEEG_tier3_FOMAML \
  --config=./config_test_eval.json
```

## Example config file
```
{
    "workerPoolSpecs": [
      {
        "machineSpec": {
          "machineType": "n1-highmem-8",
          "acceleratorType": "NVIDIA_TESLA_T4",
          "acceleratorCount": 1
        },
        "replicaCount": "1",
        "diskSpec": {
          "bootDiskType": "pd-ssd",
          "bootDiskSizeGb": 200
        },
        "containerSpec": {
          "imageUri": "us-central1-docker.pkg.dev/aif-usr-p-dsec-nex-867b/shared-aif-artifact-registry-docker-867b/spikenet2-fomaml:latest",
          "command": ["python", "test_eval_nexus.py"],
          "args": [
            "--fomaml-save-dir=gs://nex_quarantine/m356280/SpikeNet2/fomaml_results/20261106_181625",
            "--save-dir=gs://nex_quarantine/m356280/SpikeNet2/fomaml_results/20261106_181625",
            "--data-dir-aeeg=gs://nex_quarantine/m356280/SpikeNet2/aeeg/Data/",
            "--data-archive-aeeg=gs://nex_quarantine/m356280/SpikeNet2/aeeg/Data.tar.gz",
            "--csv-aeeg-full=gs://nex_quarantine/m356280/SpikeNet2/aeeg/Data/ambulatoryEEG_annotations_10162026_SpikeNet2_1sWin_lblSummary.csv",
            "--split-csv-aeeg=gs://nex_quarantine/m356280/SpikeNet2/aeeg/ambulatoryEEG_tiered_split_10282026.csv",

            "--lbl-spike=sharp_wave,periodic_discharge,spike,spike_n_wave",
            "--lbl-baseline=background,artifact,benign_variant",

            "--target-tier=3",
            "--inner-lr=1e-2",
            "--n-inner-steps=5",
            "--inner-batch-size=16",
            "--num-workers=8",
            "--cache-workers=128"
          ]
        }
      }
    ],
    "serviceAccount": "gsa6-va-prj-aif-p-m356280-867b@aif-usr-p-dsec-nex-867b.iam.gserviceaccount.com"
  }
```

- image URI should be under NEX project: `us-central1-docker.pkg.dev/aif-usr-p-dsec-nex-867b/shared-aif-artifact-registry-docker-867b/`
- All the google cloud buckets should be under `gs://nex_quarantine/`, or any other buckets under NEX project
- Remember to add additional `serviceAccount` variable: `gsa6-va-prj-aif-p-m356280-867b@aif-usr-p-dsec-nex-867b.iam.gserviceaccount.com`
- To check the access that certain SA has, run the following code
  ```
  from google.cloud import bigquery

  client = bigquery.Client(project="aif-usr-p-dsec-nex-867b")
  sa = "gsa6-va-prj-aif-p-m356280-867b@aif-usr-p-dsec-nex-867b.iam.gserviceaccount.com"

  rows = list(client.query(f"""
      SELECT source_id, dataset
      FROM `aif-usr-p-dsec-nex-867b.nex_admin.source_visibility`
      WHERE user_identifier = '{sa}'
      AND dataset = 'nex_dev'
  """).result())
  print(rows)
  ```