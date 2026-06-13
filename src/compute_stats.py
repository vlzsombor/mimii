from torch.utils.data import Dataset
from __init__ import DATA_DIR
from dataset import MIMIIDataset
from DatasetType import DatasetType
from sklearn.model_selection import train_test_split
import soundfile as sf


files = MIMIIDataset.GetFiles(
    [f"{str(DATA_DIR)}/fan/id_00/normal/"], DatasetType.FULL
)


_, test = train_test_split(files, test_size=1000)


for i in test:
    data, _ = sf.read(i)



