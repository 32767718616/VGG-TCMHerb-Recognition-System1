import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # 允许继续执行
os.environ["OMP_NUM_THREADS"] = "1"

import time
import paddle
from model import VGGNet
import os
import sys
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from base_fun import load_image
from parameters import train_parameters
from base_fun import get_data_list
from parameters import train_parameters

get_data_list(train_parameters['target_path'],
              train_parameters['train_list_path'],
              train_parameters['eval_list_path'])
# 标签集
label_dic = train_parameters['label_dict']

# 加载训练过程保存的最后一个模型
model__state_dict = paddle.load('checkpoints/save_dir_final.pdparams')
model_predict = VGGNet()
model_predict.set_state_dict(model__state_dict) 
model_predict.eval()
infer_imgs_path = os.listdir("Chinese Medicine")
# print(infer_imgs_path)

# 预测所有图片
for infer_img_path in infer_imgs_path:
    infer_img = load_image("Chinese Medicine/"+infer_img_path)
    infer_img = infer_img[np.newaxis,:, : ,:]  #reshape(-1,3,224,224)
    infer_img = paddle.to_tensor(infer_img)
    result = model_predict(infer_img)
    lab = np.argmax(result.numpy())
    print("样本: {},被预测为:{}".format(infer_img_path,label_dic[str(lab)]))
    img = Image.open("Chinese Medicine/"+infer_img_path)
    plt.imshow(img)
    plt.axis('off')
    plt.show()
    sys.stdout.flush()
    time.sleep(0.5)