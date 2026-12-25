import torch 
import pickle
from transformers import AutoTokenizer

model = pickle.load(open('model1.pkl', 'rb'))

tokenizer = pickle.load(open('tokenizer5.pkl', 'rb'))

def predict(text):
    model.eval()
    inputs = tokenizer(text, max_length=100, truncation=True, padding='max_length', return_tensors='pt')
    with torch.no_grad():
        prediction = model(inputs['input_ids'].squeeze(1), inputs['attention_mask'].squeeze(1)).squeeze(1)
    return prediction.round().item()


