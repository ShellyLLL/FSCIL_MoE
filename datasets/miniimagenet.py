import csv
import os

from .dataset_base import DatasetBase


class MiniImagenet(DatasetBase):

    def __init__(self, root):
        super(MiniImagenet, self).__init__(root=root, name='miniimagenet')

        self.root = root
        self.classes = CLASSES

        self.image_folder = os.path.join(self.root, 'miniimagenet/images')
        self.split_folder = os.path.join(self.root, 'miniimagenet/split')
        self.class2index = {}
        self.train_data, self.train_targets = self.load_data_targets_from_csv(
            os.path.join(self.split_folder, 'train.csv'), training=True)
        self.test_data, self.test_targets = self.load_data_targets_from_csv(
            os.path.join(self.split_folder, 'test.csv'))
        self.gpt_prompt_path = None

    def load_data_targets_from_csv(self, csv_path, *, training=False):
        with open(csv_path, newline='', encoding='utf-8-sig') as f:
            reader = csv.reader(f)
            next(reader, None)
            rows = []
            for row in reader:
                if not row or not any(field.strip() for field in row):
                    continue
                if len(row) != 2 or not all(field.strip() for field in row):
                    raise ValueError(f"Invalid MiniImageNet row {reader.line_num} in {csv_path}")
                rows.append((row[0].strip(), row[1].strip()))
        if training:
            # Preserve training source order for the fixed Support manifest.
            # For the standard WNIDs, tie numeric IDs to CLASSES even when
            # train.csv has been shuffled. Other formats retain train order.
            labels = list(dict.fromkeys(label for _, label in rows))
            if set(labels).issubset(WNID_TO_INDEX):
                self.class2index = {label: WNID_TO_INDEX[label] for label in labels}
            else:
                self.class2index = {label: i for i, label in enumerate(labels)}
        data, targets = [], []
        for path, label in rows:
            if label not in self.class2index:
                raise ValueError(f"MiniImageNet test label {label!r} is missing from train.csv")
            data.append(os.path.join(self.image_folder, path))
            targets.append(self.class2index[label])
        return data, targets

    def get_class_name(self):
        return self.classes
    
    def get_train_data(self):
        return self.train_data, self.train_targets
    
    def get_test_data(self):
        return self.test_data, self.test_targets



CLASSES = ['house finch', 'robin', 'triceratops', 'green mamba', 'harvestman', 
           'toucan', 'goose', 'jellyfish', 'nematode', 'king crab', 'dugong', 
           'Walker hound', 'Ibizan hound', 'Saluki', 'golden retriever', 'Gordon setter', 
           'komondor', 'boxer', 'Tibetan mastiff', 'French bulldog', 'malamute', 'dalmatian', 
           'Newfoundland', 'miniature poodle', 'white wolf', 'African hunting dog', 'Arctic fox', 
           'lion', 'meerkat', 'ladybug', 'rhinoceros beetle', 'ant', 'black-footed ferret', 
           'three-toed sloth', 'rock beauty', 'aircraft carrier', 'ashcan', 'barrel', 'beer bottle', 
           'bookshop', 'cannon', 'carousel', 'carton', 'catamaran', 'chime', 'clog', 'cocktail shaker', 
           'combination lock', 'crate', 'cuirass', 'dishrag', 'dome', 'electric guitar', 'file', 'fire screen', 
           'frying pan', 'garbage truck', 'hair slide', 'holster', 'horizontal bar', 'hourglass', 'iPod', 'lipstick', 
           'miniskirt', 'missile', 'mixing bowl', 'oboe', 'organ', 'parallel bars', 'pencil box', 'photocopier',
            'poncho', 'prayer rug', 'reel', 'school bus', 'scoreboard', 'slot', 'snorkel', 'solar dish', 
            'spider web', 'stage', 'tank', 'theater curtain', 'tile roof', 'tobacco shop', 'unicycle', 'upright', 
            'vase', 'wok', 'worm fence', 'yawl', 'street sign', 'consomme', 'trifle', 'hotdog', 'orange', 'cliff', 
            'coral reef', 'bolete', 'ear']


# Canonical MiniImageNet synsets, in the same order as CLASSES above.
WNID_TO_INDEX = {name: i for i, name in enumerate("""
n01532829 n01558993 n01704323 n01749939 n01770081 n01843383 n01855672 n01910747 n01930112 n01981276
n02074367 n02089867 n02091244 n02091831 n02099601 n02101006 n02105505 n02108089 n02108551 n02108915
n02110063 n02110341 n02111277 n02113712 n02114548 n02116738 n02120079 n02129165 n02138441 n02165456
n02174001 n02219486 n02443484 n02457408 n02606052 n02687172 n02747177 n02795169 n02823428 n02871525
n02950826 n02966193 n02971356 n02981792 n03017168 n03047690 n03062245 n03075370 n03127925 n03146219
n03207743 n03220513 n03272010 n03337140 n03347037 n03400231 n03417042 n03476684 n03527444 n03535780
n03544143 n03584254 n03676483 n03770439 n03773504 n03775546 n03838899 n03854065 n03888605 n03908618
n03924679 n03980874 n03998194 n04067472 n04146614 n04149813 n04243546 n04251144 n04258138 n04275548
n04296562 n04389033 n04418357 n04435653 n04443257 n04509417 n04515003 n04522168 n04596742 n04604644
n04612504 n06794110 n07584110 n07613480 n07697537 n07747607 n09246464 n09256479 n13054560 n13133613
""".split())}
