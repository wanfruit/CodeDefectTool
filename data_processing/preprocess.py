import pandas as pd
import json
import os

def preprocess_codexglue(input_file, output_file):
    """
    Preprocesses the CodeXGLUE dataset.
    """
    data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)

def preprocess_msr(input_file, output_file):
    """
    Preprocesses the MSR dataset.
    """
    df = pd.read_csv(input_file)
    df.to_csv(output_file, index=False)

def preprocess_benchmark_java(input_dir, output_file):
    """
    Preprocesses the BenchmarkJava dataset.
    """
    data = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith('.java'):
                with open(os.path.join(root, file), 'r', encoding='utf-8') as f:
                    code = f.read()
                    data.append({'code': code, 'label': 'unknown'}) # Label needs to be determined
    
    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)


if __name__ == '__main__':
    # Create output directories if they don't exist
    if not os.path.exists('data_processing/processed_data'):
        os.makedirs('data_processing/processed_data')

    # Preprocess CodeXGLUE
    preprocess_codexglue('CodeXGLUE-main/Code-Code/Defect-detection/dataset/train.jsonl', 'data_processing/processed_data/codexglue_train.csv')
    preprocess_codexglue('CodeXGLUE-main/Code-Code/Defect-detection/dataset/valid.jsonl', 'data_processing/processed_data/codexglue_valid.csv')
    preprocess_codexglue('CodeXGLUE-main/Code-Code/Defect-detection/dataset/test.jsonl', 'data_processing/processed_data/codexglue_test.csv')

    # Preprocess MSR
    preprocess_msr('MSR_20_Code_vulnerability_CSV_Dataset-master/all_c_cpp_release2.0.csv', 'data_processing/processed_data/msr_c_cpp.csv')

    # Preprocess BenchmarkJava
    preprocess_benchmark_java('BenchmarkJava-master/src/main/java/org/owasp/benchmark/testcode', 'data_processing/processed_data/benchmark_java.csv')
