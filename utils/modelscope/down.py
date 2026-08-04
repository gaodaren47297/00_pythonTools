from modelscope.msdatasets import MsDataset
ds = MsDataset.load('DatatangBeijing/189VideosElectricBicycleEnteringElevatorData', subset_name='default', split='train')

# 人车目标检测项目
# from modelscope.msdatasets import MsDataset
# ds =  MsDataset.load('rey111/Cars')