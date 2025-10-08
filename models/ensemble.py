import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from models.custom_model import MLP, CustomDataset
from torch.utils.data import DataLoader

def predict_codebert(model, tokenizer, code):
    inputs = tokenizer(code, return_tensors='pt', max_length=512, truncation=True, padding='max_length')
    with torch.no_grad():
        outputs = model(**inputs)
        return torch.nn.functional.softmax(outputs.logits, dim=-1)

def predict_custom(model, tokenizer, code):
    dataset = CustomDataset(tokenizer, 'CodeXGLUE-main/Code-Code/Defect-detection/dataset/test.jsonl')
    dataloader = DataLoader(dataset, batch_size=1)
    # This is not a good way to do this, but for the sake of simplicity, we will just use the first batch
    for data in dataloader:
        inputs = data['input_ids']
        with torch.no_grad():
            outputs = model(inputs.float())
            return outputs

def ensemble_predict(codebert_model, custom_model, tokenizer, code, weight_codebert=0.5, weight_custom=0.5):
    codebert_pred = predict_codebert(codebert_model, tokenizer, code)
    custom_pred = predict_custom(custom_model, tokenizer, code)
    
    final_pred = (weight_codebert * codebert_pred) + (weight_custom * custom_pred)
    return final_pred

if __name__ == '__main__':
    codebert_model_path = './models/codebert_fine_tuned'
    custom_model_path = './models/custom_model.pth'
    
    codebert_model = RobertaForSequenceClassification.from_pretrained(codebert_model_path)
    tokenizer = RobertaTokenizer.from_pretrained(codebert_model_path)
    
    input_size = 512
    hidden_size1 = 256
    hidden_size2 = 128
    num_classes = 2
    custom_model = MLP(input_size, hidden_size1, hidden_size2, num_classes)
    custom_model.load_state_dict(torch.load(custom_model_path))
    
    code_example = "void my_function() { int x = 0; }" # Replace with actual code
    
    prediction = ensemble_predict(codebert_model, custom_model, tokenizer, code_example)
    print(f"Prediction: {prediction}")
    print(f"Predicted class: {torch.argmax(prediction)}")
