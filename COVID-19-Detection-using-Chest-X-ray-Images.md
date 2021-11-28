## Table of Contents

* [Aim](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#aim)
* [Objective](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#objective)
* [Introduction](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#introduction)
* [Methodology](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#methodology)
> * [Basic CNN](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#basic-cnn)
> * [VGG16](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#vgg16)
> * [Resnet60](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#resnet60)
> * [EfficientNetB6](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#efficientnetB6)
* [Results](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#results)
* [Challenges](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#challenges)
* [Conclusion](https://github.com/Aqdusc/COVID-19-Analysis/wiki/COVID-19-Detection-using-Chest-X-ray-Images#conclusion)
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
![Barplot](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Screenshots/Barplot_of_Dataset.png)

## Methodology
> ### Basic CNN
> [CNN Source Code](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Models/CNN.ipynb)
>  ### VGG16
> [VGG16 Source Code](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Models/VGG16.ipynb)
>  ### Resnet50
> [Resnet50 Source Code](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Models/ResNet50.ipynb)
>  ### EfficientNetB6
> [EfficentNetB6 Source Code](https://github.com/Aqdusc/COVID-19-Analysis/blob/main/Models/EfficentNetB6.ipynb)

## Results

## Challenges

## Conclusion

## References
* https://www.analyticsvidhya.com/blog/2020/08/top-4-pre-trained-models-for-image-classification-with-python-code/




