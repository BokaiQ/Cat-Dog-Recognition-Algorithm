# This is a sample Python script.

# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.
import datetime


def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print("------------message------------")
    print(f'{name}\r\n')  # Press Ctrl+F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
# if __name__ == '__main__':
#     print_hi('PyCharm')

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
import dataset
import tensorflow as tf
import time
from datetime import timedelta
import math
import random
import numpy as np
from numpy.random import seed
import matplotlib.pyplot as plt
seed(10)
tf.random.set_seed(10)
tf.compat.v1.reset_default_graph()
tf.compat.v1.disable_eager_execution()
# ------------parameter define------------
batch_size = 24
classes = ['dogs','cats']
num_classes = len(classes)
#20% will be uses for validation
validaton_size = 0.2
img_size = 128
num_channels = 3
train_path='training_data'

data = dataset.read_train_sets(train_path,img_size,classes,validaton_size)
print_hi("read data sucessfully")
# print(len(data.train.labels))
print('the number of training data is:\t\t{}'.format(len(data.train.labels)))
print('the number of training validation is:\t\t{}'.format(len(data.valid.labels)))

session = tf.compat.v1.Session()
x = tf.compat.v1.placeholder(tf.float32,shape=[None,img_size,img_size,num_channels],name='x')
y_true = tf.compat.v1.placeholder(tf.float32,shape=[None,num_classes],name='y_true')
y_true_cls = tf.argmax(y_true,1)

filter_size_conv1 = 3
num_filters_conv1 = 32
filter_size_conv2 = 3
num_filters_conv2 = 32
filter_size_conv3 = 3
num_filters_conv3 = 64

fc_layer_size = 1024

def create_weights(shape):
    return tf.compat.v1.Variable(tf.compat.v1.truncated_normal(shape,stddev=0.05))
def create_biases(size):
    return tf.compat.v1.Variable(tf.compat.v1.constant(0.05,shape=[size]))
def create_convolutionan_layer(input,num_input_channels,con_filter_size,num_filters):
    weights = create_weights(shape=[con_filter_size,con_filter_size,num_input_channels,num_filters])
    biases = create_biases(num_filters)
    layer = tf.nn.conv2d(input=input,filters=weights,strides=[1,1,1,1],padding='SAME')
    layer += biases
    layer = tf.nn.relu(layer)
    layer = tf.nn.max_pool(input=layer,ksize=[1,2,2,1],strides=[1,2,2,1],padding='SAME')
    return layer

# change the layer into shape:len,w*h*channel
def create_flatten_layer(layer):
    layer_shape = layer.get_shape()
    # get the number of layer:w*h*channel
    num_features = layer_shape[1:4].num_elements()
    layer = tf.reshape(layer,[-1,num_features])
    return layer
def create_fc_layer(input,num_inputs,num_outputs,use_relu=True):
    weights = create_weights(shape=[num_inputs,num_outputs])
    biases = create_biases(size=num_outputs)
    layer = tf.matmul(input,weights) + biases
    layer = tf.nn.dropout(layer,rate=0.3)
    if use_relu:
        layer = tf.nn.relu(layer)
    return layer
# -----------conv layer------------#
layer_conv1 = create_convolutionan_layer(input=x,num_input_channels=num_channels,con_filter_size=filter_size_conv1,
                                         num_filters=num_filters_conv1)
layer_conv2 = create_convolutionan_layer(input=layer_conv1,num_input_channels=num_filters_conv1,con_filter_size=filter_size_conv2,
                                         num_filters=num_filters_conv2)
layer_conv3 = create_convolutionan_layer(input=layer_conv2,num_input_channels=num_filters_conv2,con_filter_size=filter_size_conv3,
                                         num_filters=num_filters_conv3)
layer_flat = create_flatten_layer(layer_conv3)
layer_fc1 = create_fc_layer(input=layer_flat,num_inputs=layer_flat.get_shape()[1:4].num_elements(),
                            num_outputs=fc_layer_size,use_relu=True)
layer_fc2 = create_fc_layer(input=layer_fc1,num_inputs=fc_layer_size,
                            num_outputs=num_classes,use_relu=False)
y_pred = tf.nn.softmax(layer_fc2,name='y_pred')
y_pred_cls = tf.argmax(y_pred,1)
learing_rate = 1e-4
loss = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(logits=y_pred,labels=y_true))
opt = tf.compat.v1.train.AdamOptimizer(learning_rate=learing_rate).minimize(loss)
correct_pred = tf.equal(y_pred_cls,y_true_cls)
accuracy = tf.reduce_mean(tf.cast(correct_pred,tf.float32))
session.run(tf.compat.v1.global_variables_initializer())

saver = tf.compat.v1.train.Saver()
total_iteration = 0
num_iteration = 6000;
loss_result = []
accuracy_result=[]
curr1 = datetime.datetime.now()
def train(num_itera):
    global total_iteration
    for i in range(total_iteration, total_iteration + num_itera):
        x_batch, y_true_batch, _, cls_batch = data.train.next_batch(batch_size)
        feed_dict_train = {x: x_batch, y_true: y_true_batch}
        _, loss_r, accuracy_r = session.run([opt, loss, accuracy], feed_dict=feed_dict_train)
        loss_result.append(loss_r)
        accuracy_result.append(accuracy_r)
        if (i % int(data.train.num_examples / batch_size) == 0)|(i==(num_itera-1)):
            saver.save(session, './dogs-cats-model/dog-cat.ckpt', global_step=i)
            print('the process is:{}%'.format(i / (total_iteration + num_itera) * 100))
            print('the accuracy is {} and the loss is {}'.format(accuracy_r, loss_r))
    total_iteration += num_itera
# for i in range(total_iteration,total_iteration+num_iteration):
#     x_batch,y_true_batch,_,cls_batch = data.train.next_batch(batch_size)
#     feed_dict_train = {x:x_batch,y_true:y_true_batch}
#     _,loss_r,accuracy_r=session.run([opt,loss,accuracy],feed_dict=feed_dict_train)
#     loss_result.append(loss_r)
#     accuracy_result.append(accuracy_r)
#     if i%int(data.train.num_examples/batch_size)==0:
#         saver.save(session,'./dogs-cats-model/dog-cat.ckpt',global_step=i)
#         print('the process is:{}%'.format(i/(total_iteration+num_iteration)*100))
#         print('the accuracy is {} and the loss is {}'.format(accuracy_r,loss_r))
train(num_iteration)
curr2 = datetime.datetime.now()
process_time = curr2-curr1
plt.Figure()
plt.plot(loss_result,color='g')
plt.xlabel("iteration")
plt.ylabel("loss")
plt.title('batch_size={},learning rate={},iteration={}'.format(batch_size,learing_rate,total_iteration))
plt.show()
plt.Figure()
plt.plot(accuracy_result)
plt.xlabel("iteration")
plt.ylabel("accuracy")
plt.title('batch_size={},learning rate={},iteration={}'.format(batch_size,learing_rate,total_iteration))
plt.show()
print("the process time is:",process_time)



print_hi("run sucessfully")
