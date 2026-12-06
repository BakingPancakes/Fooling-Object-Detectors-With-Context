# download the required COCO datasets
#curl -LO http://images.cocodataset.org/annotations/annotations_trainval2017.zip   # ~240 MB
#curl -LO http://images.cocodataset.org/zips/val2017.zip                           # ~1 GB
cd data/coco
unzip -q annotations_trainval2017.zip "annotations/instances_val2017.json" "annotations/captions_val2017.json"
unzip -q val2017.zip
cd ../../