import subprocess
import psutil
import time
import os

def analyze_code_dynamically(file_path):
    """
    Analyzes code by running it and monitoring its behavior.
    """
    process = subprocess.Popen(['python', file_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    
    p = psutil.Process(process.pid)
    
    start_time = time.time()
    
    # Monitor resource usage
    cpu_usage = []
    mem_usage = []
    
    while process.poll() is None:
        try:
            cpu_usage.append(p.cpu_percent(interval=0.1))
            mem_usage.append(p.memory_info().rss / 1024 / 1024) # in MB
        except psutil.NoSuchProcess:
            break
            
    end_time = time.time()
    
    stdout, stderr = process.communicate()
    
    return {
        "stdout": stdout.decode(),
        "stderr": stderr.decode(),
        "execution_time": end_time - start_time,
        "avg_cpu_usage": sum(cpu_usage) / len(cpu_usage) if cpu_usage else 0,
        "max_cpu_usage": max(cpu_usage) if cpu_usage else 0,
        "avg_mem_usage_mb": sum(mem_usage) / len(mem_usage) if mem_usage else 0,
        "max_mem_usage_mb": max(mem_usage) if mem_usage else 0,
    }

if __name__ == '__main__':
    # Create a dummy python file to test
    with open('test_dynamic.py', 'w') as f:
        f.write("import time\n\nprint('Hello from dynamic analysis')\n\ntime.sleep(1)\n")
        
    results = analyze_code_dynamically('test_dynamic.py')
    print(results)
    
    os.remove('test_dynamic.py')
