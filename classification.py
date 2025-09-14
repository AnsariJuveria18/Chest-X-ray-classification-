import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers,models

img_size=224
batch_size=32

train_dir="chest_xray/train"
val_dir="chest_xray/val"
test_dir="chest_xray/test"

train_datagen=ImageDataGenerator(rescale=1./255,rotation_range=20,zoom_range=0.2,horizontal_flip=True)

val_test_gen=ImageDataGenerator(rescale=1.0/255)


train_generator=train_datagen.flow_from_directory(train_dir,target_size=(img_size,img_size),
                                  batch_size=32,class_mode="binary")

validation_generator=val_test_gen.flow_from_directory(val_dir,target_size=(224,224),batch_size=32,class_mode="binary")



test_generator=val_test_gen.flow_from_directory(test_dir,target_size=(224,224),batch_size=32,class_mode="binary",shuffle=False)

#loading a pretrained model
base_model=VGG16(weights="imagenet",include_top=False,input_shape=(img_size,img_size,3))
#freezing base model layers
for layer in base_model.layers:
    layer.trainable=False
model = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

model.fit(train_generator,validation_data=validation_generator,epochs=10)

loss,accuracy=model.evaluate(test_generator)
print(loss,accuracy)
model.save("pneumonia.h5")