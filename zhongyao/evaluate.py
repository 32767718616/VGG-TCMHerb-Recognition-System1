import paddle
import numpy as np
from model import VGGNet
from base_fun import dataset
# 模型评估
from base_fun import get_data_list
from parameters import train_parameters

get_data_list(train_parameters['target_path'],
              train_parameters['train_list_path'],
              train_parameters['eval_list_path'])
#评估数据加载
eval_dataset = dataset('D:/PyProject/zhongyao',mode='eval')
eval_loader = paddle.io.DataLoader(eval_dataset, batch_size = 8, shuffle=False)

# 加载训练过程保存的最后一个模型
model__state_dict = paddle.load('checkpoints/save_dir_final.pdparams')
model_eval = VGGNet()
model_eval.set_state_dict(model__state_dict)
model_eval.eval()
accs = []
# 开始评估
for _, data in enumerate(eval_loader()):
    x_data = data[0]
    y_data = data[1]
    predicts = model_eval(x_data)
    acc = paddle.metric.accuracy(predicts, y_data)
    accs.append(float(acc.numpy()))
print('模型在验证集上的准确率为：',np.mean(accs))