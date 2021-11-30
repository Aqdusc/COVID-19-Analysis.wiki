## Table of Contents

* [Aim](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#aim)
* [Objective](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#objective)
* [Introduction](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#introduction)
* [About Dataset](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#about-dataset)
* [Methodology](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#methodology)
> * [Basic CNN](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#basic-cnn)
> * [VGG16](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#vgg16)
> * [Resnet60](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#resnet60)
> * [EfficientNetB6](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#efficientnetB6)
* [User Interface](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#user-interface)
* [Results](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#results)
* [Challenges](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#challenges)
* [Conclusion and Future Scope](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#conclusion-and-future-scope)
* [Project Video](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#project-video)
* [References](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#references)

## Aim
The domain of the project is related to the health sector specifically targeted to the detection of coronavirus through X-ray images of the lungs. Our project proposal employs principles of deep learning to train the images of the lungs classified as normal, pneumonia, lung opacity, and COVID-19 positive. It extracts features from these images and creates an efficient model which can be used by medical professionals to detect COVID-19 in patients by simply scanning the X-rays of the chest and using our trained model to classify it correctly and will help to speed up the testing process.
</br>

## Objective
The objective of our project is to create an image classification model using the principles of deep learning (Resnet50, VGG16, CNN, and EfficientNetB6) that takes X-ray images of the lungs as input and tries to correctly predict whether the X-ray indicates the person is normal, has lung opacity or pneumonia or is COVID-19 positive. For this, we use the COVID-19 radiography database to train our model which we will develop along the course of this project. The end-users which supposedly are medical professionals will feed the image to the project interface which is in the form of a web application and will get the results along with the accuracy with which it has been classified.

## Introduction
COVID-19 is a highly contagious disease caused by the newly discovered coronavirus strain called SARS-CoV-2. Most individuals infected with the COVID-19 virus usually experience mild to moderate respiratory illness and recover without any special treatment. It is the elderly and the individuals who have co-morbidity like underlying heart conditions, diabetes, respiratory illness who develop a serious illness that can result in death. 

The COVID-19 pandemic has caused a massive loss of human life around the whole world in a period of 1 year and has presented an unimaginable challenge to food systems, public health, and the normal workflow of the world. The social and economic disruption caused by the pandemic has been devastating, almost 3.3 billion global workforces are at risk of losing their livelihoods which is nearly half of the world’s total workforce.

As we all know that we are in midst of a pandemic that has taken millions of lives all over the world, and even with the vaccines out in the market and being administered to the public in the fastest way possible the cases of COVID-19 keep soaring as the virus keeps altering itself to adapt to the vaccines and target people more easily. This causes people to take tests for COVID-19 which comes in two forms either RT-PCR or quick antigen-testing, but there are many who usually go in for chest X-ray scans first before taking the test, so what our project tries to do is create a training model with images of these chest X-rays which have been classified as normal, COVID-19 positive and pneumonia. We then scan these images and predict the output which can then be used as a basis for further treatment of the patient quickly without the need of taking the test which usually takes about 4 - 48 hours to correctly identify the result. Our technique is not going to be 100 percent accurate, but a faster analysis coupled with the medical professional’s diagnosis can lead to quick assessment and faster treatment solutions which can save a person’s life in these dire times.

## About Dataset
The dataset has been taken from the [COVID-19 Radiography Database](https://www.kaggle.com/tawsifurrahman/covid19-radiography-database) available on Kaggle. It was collected by researchers from various different countries who collaborated together with doctors to get them. Dataset consists of images from each of the four labels which are normal, viral pneumonia, lung opacity, and COVID-19 separately stored in their respective folder. The dataset was created with a particular set of images in each category and is being updated with new images on a timely basis with a major increase in X-ray images of patients with COVID-19. The dataset used for this project has **3616 COVID-19, 10192 Normal, 6012 Lung Opacity, and 1345 Pneumonia** X-ray images.

### Class Distribution in the dataset

![Barplot](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/Barplot_of_Dataset.jpeg)

### Data Pre-Processing:

To preprocess our image dataset we have used Tensorflow’s ImageDataGenerator library. We augmented the training dataset by changing the zoom range to 0.2 and set the sample mean of each image data to 0. We also performed sample-wise-standard-normalization and performed a rescale of 1./255 for each image followed by a validation split of 0.2 on the dataset. As for the validation data, no data augmentation was performed. The batch size of the training and validation data was set to 32. Hence we obtained 16933 images for the training data and 4232 images for the validation data pre-processed.

![preprocess](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/Pre_Processed_Images.png)

## Methodology
### Basic CNN

[CNN Source Code](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Models/CNN.ipynb)

We have created a custom Convolutional Neural Network which consists of Dense layers starting from 16 layers to 256 layers followed by dropout layers and batch normalization layers to avoid overfitting. A total of 88,733,508 params were trained.

**Model summary for CNN**

![CNN](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/CNN_Model_Summary.png)

</br>

### VGG16

[VGG16 Source Code](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Models/VGG16.ipynb)

It is a convolutional neural network model proposed by K. Simonyan and A. Zisserman from the University of Oxford in the paper “Very Deep Convolutional Networks for Large-Scale Image Recognition”. The model achieves 92.7% top-5 test accuracy in ImageNet, which is a dataset of over 14 million images belonging to 1000 classes. It makes the improvement over AlexNet by replacing large kernel-sized filters (11 and 5 in the first and second convolutional layer, respectively) with multiple 3×3 kernel-sized filters one after another. 
We trained the model using 32 batch sizes and ran it for 10 epochs. Callback methods such as early checkpointing and model checkpoint were used to save the best models.

**Model summary for VGG16**

![VGG16](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/VGG16_Model_Summary.png)

</br>

### ResNet50

[Resnet50 Source Code](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Models/ResNet50.ipynb)

Deep residual networks like the popular ResNet-50 model is a convolutional neural network (CNN) that is 50 layers deep. ResNet is a powerful backbone model that is used very frequently in many computer vision tasks. It uses a skip connection to add the output from an earlier layer to a later layer. This helps mitigate the vanishing gradient problem.

**Model summary for ResNet50**

![ResNet50](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/ResNet50_Model_Summary.png)

</br>

### EfficientNetB6

[EfficentNetB6 Source Code](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Models/EfficentNetB6.ipynb)

EfficientNet is a convolutional neural network architecture and scaling method that uniformly scales all dimensions of depth/width/resolution using a compound coefficient. Unlike conventional practice that arbitrary scales these factors, the EfficientNet scaling method uniformly scales network width, depth, and resolution with a set of fixed scaling coefficients.

**Model summary for EfficientNetB6**

![EfficientNetB6](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/EfficientNetB6_Model_Summary.png)

## User Interface

[Heroku App Link]( https://covid19-radiography.herokuapp.com/)

The application uses Flask to predict the 4 types of X-ray images (Covid, Normal, Viral Pneumonia, and Lung Opacity). The first step is to ensure that Python and Flask are installed. Next, we designed the web page using HTML and CSS files. The app.py file contains the requested rendering of URLs of GET and POST methods on the server.

We need two files to deploy an application: Procfile and requirements. The Procfile contains information about web and app.py. A Requirements file contains the package information Heroku needs to install to build the web app. Once the required setup is done, we deploy the application on "Heroku".

### **Homepage to upload the images**

![HomePage](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/Frontend_Screenshots/Web_Page.JPG)


### **Prediction on COVID X-ray image**

![COVID](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/Frontend_Screenshots/Covid_Prediction.JPG)


### **Prediction on LUNG OPACITY X-ray image**

![opacity](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/Frontend_Screenshots/Lung_Opacity_Prediction.JPG)


### **Prediction on VIRAL PNEUMONIA X-ray image**

![viral](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/Frontend_Screenshots/Viral_Pneumonia_Prediction.JPG)


### **Prediction on a NORMAL X-ray image**

![normal](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/Frontend_Screenshots/Normal_Prediction.JPG)


## Results
To generate the results using the deep learning models, firstly the radiography-dataset was split into a training dataset consisting of 16933 images and the validation dataset consisting of 4232 images using a validation split factor of 0.2. As for the models (VGG16, ResNet50, EfficientNetB6 and CNN) used to train the datasets, checkpointing was used for each of the epochs in each model to find the best one and save it in an h5 file format. 10 epochs were carried out for each model with all the steps of the epochs performed with the verbose being fit to 1 so as to visualize and understand each epoch and the improvement in the model in terms of accuracy and loss. The primary optimizer used was the adam optimizer as it fits well for image classification training as demonstrated in the paper “Descending through a Crowded Valley — Benchmarking Deep Learning Optimizers” by authors “Robin M. Schmidt Frank Schneider Philipp Hennig”.

**The following table depicts the Run-Times for training each model-**

Model | VGG16 | ResNet50 | EfficientNetB6 | CNN | 
--- | --- | --- | --- |--- |
Runtime | 87.6 Minutes | 50.1 Minutes | 153.2 Minutes | 53.31 Minutes | 

**Following are the Training and Validation Accuracy and Loss graphs for each of the Deep Learning Model Used.**

#### CNN:

![CNN](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/Training%20and%20validation%20accuracy%20and%20loss%20for%20CNN.JPG)


#### VGG16:

![VGG16](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/Training%20and%20validation%20accuracy%20and%20loss%20for%20VGG16.JPG)


#### ResNet50:

![ResNet50](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/Training%20and%20validation%20accuracy%20and%20loss%20for%20ResNet50.JPG)


#### EfficientNetB6:
 
![EfficientNetB6](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/Training%20and%20validation%20accuracy%20and%20loss%20for%20EfficientNetB6.JPG)

**Finally, the accuracy and loss results obtained for each of the models are enlisted in the table below.**

Model | Training Accuracy | Training Loss | Validation Accuracy | Validation Loss | 
--- | --- | --- | --- |--- |
CNN | 90.70 | 24.98 | 89.70 | 28.59 | 
VGG16 | 89.36 | 28.21 | 88.28 | 33.62 |
ResNet50 | 80.38 | 49.15 | 83.36 | 44.52 | 
EfficinetNetB6 | 48.15 | 116.21 | 48.16 | 116.24 | 

Hence we can see the best pre-trained model results were obtained using VGG16 and the CNN model used by tuning the hyperparameters and adding convolutional layers resulting in also a pretty good train and validation accuracy.
Lastly, for our web application, we have used the trained VGG16 model (.h5 format) to predict the test images into the Four classes respectively which are Covid, Normal, Opacity, and Viral Pneumonia.


## Challenges

Finding the right model to train the dataset was one of the major challenges in this project. We had to go through pre-trained models available in the field of deep learning thoroughly to adopt the best ones for our project and thus through some research found VGG16, ResNet50, and EfficientNetB6 as the best choices. Another challenge faced was how to pre-process the dataset and to what extent i.e., the amount of augmentation needed to be performed. Finally, the last major challenge was tuning the hyperparameters, like how many layers to add additionally to the pre-trained models, how many epochs to run, steps per epoch, batch size, and optimizer which best suits our model for image classification which helps improve the learning rate after each epoch and indirectly decreasing the training and validation loss.


## Conclusion and Future Scope

Different pre-trained deep learning networks were applied to identify the best deep learning technique in detecting COVID-19. We observed that deep networks performed well in classifying COVID-19, healthy, lung opacity, and viral pneumonia CXR images—especially the VGG16 and CNN networks, which surpassed other networks in all metrics. The results also showed the superiority of VGG16, CNN, and RestNet50 in identifying COVID-19 CXR images with high sensitivity and accuracy. Despite the high precision of VGG16, excellence in high performance remained. The classification accuracy of 89% is achieved with training VGG16 and CNN models. This study demonstrated that deep learning with X-ray imaging might be able to extract significant biological markers that are related to the COVID-19 disease.

However, this project does have its shortcomings. In particular, a more detailed analysis requires a larger amount of patient data, especially COVID-19 data in terms of Chest Radiography images showcasing all types of viruses' effects on the lungs for better classification and results. After all, effective deep learning models are usually trained on more than a million images, a number that is difficult to obtain in the medical domain. Besides, there is a possibility that training deep neural networks on limited dataset results in overfitting and hinders its generalization. We will continue to enhance the accuracy of our models as part of our project research.

## Project Video
[![Video](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/Frontend_Screenshots/Web_Page.JPG)](https://www.youtube.com/watch?v=tKZU2X3mYRE)

## References
* https://www.analyticsvidhya.com/blog/2020/08/top-4-pre-trained-models-for-image-classification-with-python-code/
* https://www.kaggle.com/tawsifurrahman/covid19-radiography-database
* https://neurohive.io/en/popular-networks/vgg16/
* https://image-net.org/
* https://towardsdatascience.com/understanding-and-coding-a-resnet-in-keras-446d7ff84d33
* https://keras.io/api/applications/efficientnet/
* https://arxiv.org/ftp/arxiv/papers/2004/2004.12823.pdf
* https://doi.org/10.1016/j.compbiomed.2021.104319





