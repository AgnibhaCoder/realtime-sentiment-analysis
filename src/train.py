
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
os.environ["PYTHONUTF8"]="1"
'''
to fix encoding and change default to utd-8 
'''

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi
from keras.layers import TextVectorization
from preprocess import clean_text,max_nb_words,max_sequence_length
from model_def import create_lstm_model
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split



def run_training():
    load_dotenv()
    os.environ['KAGGLE_USERNAME']=os.getenv('KAGGLE_USERNAME')
    os.environ['KAGGLE_KEY']=os.getenv('KAGGLE_KEY')
    api=KaggleApi()
    try:
        api.authenticate()
    except Exception as e:
        print(f"kaggle authentication failed:{e}")
        return
    
    dataset='kazanova/sentiment140'
    data_dir='./data'
    os.makedirs(data_dir,exist_ok=True)

    print(f"downloading {dataset}")

    api.dataset_download_files(dataset,path=data_dir,unzip=True)

    print("loading and preprocessing data")

    csv_path=os.path.join(data_dir,'training.1600000.processed.noemoticon.csv')
    df=pd.read_csv(csv_path,encoding='latin-1',header=None)
    #df=df.sample(frac=1,random_state=42).reset_index(drop=True)#shuffling the data
    df=df.sample(n=100000,random_state=42).reset_index(drop=True)
    df=df[[0,5]]
    df.columns=['sentiment','text']

    df=df[df['sentiment']!=2]
    df['sentiment']=df['sentiment'].replace(4,1)

    df['text']=df['text'].astype(str).apply(clean_text)

    print(df['sentiment'].value_counts(normalize=True))

    X=df["text"].values.astype(str)
    y=df['sentiment'].values.astype('float32')

    X_train,X_val,y_train,y_val=train_test_split(
        X,y,test_size=0.1,random_state=42,stratify=y
    )

    vectorizer=TextVectorization(
        max_tokens=max_nb_words,
        split="whitespace",
        output_mode="int",
        output_sequence_length=max_sequence_length
    )
    vectorizer.adapt(X_train)
    vocab_size=len(vectorizer.get_vocabulary())

    print("vectorizing data")
    X_train_vec=vectorizer(X_train)
    X_val_vec=vectorizer(X_val)
    print("initialising lstm model")
    model=create_lstm_model(vocab_size,max_sequence_length)
    model.summary()
    model.fit(X_train_vec,y_train,validation_data=(X_val_vec,y_val),epochs=8,batch_size=32,shuffle=True)
    
    print("wrapping into end to end model")
    import tensorflow as tf
    from keras import layers,Model

    api_inputs=layers.Input(shape=(),dtype=tf.string,name="text_input")
    vectorized_output=vectorizer(api_inputs)
    model_outputs=model(vectorized_output)

    end_to_end_model=Model(api_inputs,model_outputs)


    model_dir='./models'
    os.makedirs(model_dir,exist_ok=True)

    end_to_end_model.save(os.path.join(model_dir,'sentiment_lstm.keras'))

    print(f"training complete. Artifacts saved in {model_dir}")

if __name__=="__main__":
    run_training()

    