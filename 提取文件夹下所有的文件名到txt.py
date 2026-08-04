import os

def get_filenamelist_txt(dir,save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    savepath=os.path.join(save_dir,fr'{os.path.basename(dir)}.txt')
    if os.path.exists(savepath):
        os.remove(savepath)


    names = os.listdir(dir)


    for name in names:
        with open(savepath,'a',encoding='utf-8') as f:
            f.write(name+'\n')


if __name__ == '__main__':
    get_filenamelist_txt('F:\data_car_only',fr"F:\zpf")