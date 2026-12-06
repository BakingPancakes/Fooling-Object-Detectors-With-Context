# Fooling-Object-Detectors-With-Context
## Project Description
How is object detector accuracy impacted by the context surrounding an object, and if that object is edited into the context how does the edit quality affect accuracy?

## Environment setup (local)
For any notebooks run locally, first create/activate the anaconda environment and download the required libraries.
```
conda create -n projectenv python=3.11
conda activate projectenv
pip install -r requirements.txt
```
Then download the validation data from the COCO2017 and COCO annotations datasets (not training since we use pretrained models)
```
bash coco_download.sh
```

Skip the Google Colab environment setup cell for each notebook when running locally.

## Environment setup (collab)
Either use the Colab extension with VS Code to have Colab as an environment option, OR upload the data to Google Drive directly. In my experience, the Colab extension is much easier.

The setup is performed in-line for each notebook. Skip this cell if you are running locally.

Sources:
- https://pmc.ncbi.nlm.nih.gov/articles/PMC8459751/
- https://ijcai.org/proceedings/2022/0089.pdf
- https://ieeexplore.ieee.org/document/10943372
- https://arxiv.org/abs/2506.22274
- https://arxiv.org/abs/2506.00721
- https://link.springer.com/chapter/10.1007/978-3-319-10602-1_48
