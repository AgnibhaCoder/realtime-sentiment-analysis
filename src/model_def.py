from keras.models import Sequential
from keras.layers import Embedding,LSTM,Dense,Input,Dropout


def create_lstm_model(vocab_size,max_sequence_length):
    model=Sequential([
        Input(shape=(max_sequence_length,),dtype="int32"),
        Embedding(input_dim=vocab_size,output_dim=128),
        LSTM(128,return_sequences=False),
        Dropout(0.5),
        Dense(1,activation='sigmoid')
    ])
    
    model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['binary_accuracy'])

    return model
