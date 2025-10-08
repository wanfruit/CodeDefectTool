import os
from pathlib import Path

BASE = Path("data_processing/processed_data")
BASE.mkdir(parents=True, exist_ok=True)

# 1) Binary dataset for CodeBERT fine-tuning (columns: func,target)
binary_train = """func,target
print('ok'),0
user = input('cmd:'); eval(user),1
import os; os.system('echo hi'),1
console.log('safe'),0
eval('alert(1)'),1
#include <stdio.h>
#include <string.h>
int main(){ char buf[4]; strcpy(buf, "overflow"); return 0; },1
#include <stdio.h>
#include <string.h>
int main(){ char buf[8]; snprintf(buf, sizeof(buf), "%s", "ok"); return 0; },0
public class Main{ public static void main(String[] a){ System.out.println("hi"); } },0
public class Main{ public static void main(String[] a){ try{ Runtime.getRuntime().exec("ls"); } catch(Exception e){} } },1
"""

binary_valid = """func,target
print('hello'),0
import subprocess; subprocess.run(input(), shell=True),1
console.log('x'),0
var x = require('child_process').exec('ls'),1
"""

# 2) Multilabel dataset (columns: code,labels) aligned with DEFAULT_DEFECT_TYPES:
# ["memory_leak","null_pointer","buffer_overflow","double_free","uninitialized_var",
#  "format_string","command_injection","path_traversal","sql_injection","xss",
#  "weak_hash","weak_crypto","insecure_random","insecure_deserialization","rce"]
ml = []
def L(*flags):
    arr = [0]*15
    for i in flags: arr[i] = 1
    return str(arr).replace(" ", "")

# JS eval -> command_injection (6)
ml.append(("eval('alert(1)')", L(6)))
# C strcpy -> buffer_overflow (2)
ml.append(("#include <string.h>\nint main(){char b[4]; strcpy(b, \"abcde\");}", L(2)))
# C++ new without delete -> memory_leak (0)
ml.append(("int* p=new int(1); int main(){ return 0; }", L(0)))
# Python pickle.loads -> insecure_deserialization (13)
ml.append(("import pickle\npickle.loads(b'data')", L(13)))
# Java MessageDigest MD5 -> weak_hash (10)
ml.append(("java.security.MessageDigest.getInstance(\"MD5\");", L(10)))
# Python random for token -> insecure_random (12)
ml.append(("import random\nk=random.random()", L(12)))
# Path traversal -> path_traversal (7)
ml.append(("f=open('../../etc/passwd','r')", L(7)))
# SQL injection -> sql_injection (8)
ml.append(("query='select * from users where name='+user", L(8)))
# XSS -> xss (9)
ml.append(("element.innerHTML = user_input", L(9)))
# Weak crypto -> weak_crypto (11)
ml.append(("Cipher.getInstance(\"AES/ECB/PKCS5Padding\")", L(11)))
# Uninitialized var (4) (approximate C pattern)
ml.append(("int x; if(x){return 1;}", L(4)))
# double_free (3)
ml.append(("char* p=malloc(10); free(p); free(p);", L(3)))
# null_pointer (1)
ml.append(("int* p=NULL; int x=*p;", L(1)))
# format_string (5)
ml.append(("printf(user_input);", L(5)))
# rce (14) via python os.system
ml.append(("import os\nos.system(user_input)", L(14)))

ml_lines = ["code,labels"]
for code, labels in ml:
    # quote and escape inner quotes
    c = "\"" + code.replace("\"","\"\"") + "\""
    ml_lines.append(f"{c},\"{labels}\"")
multilabel_csv = "\n".join(ml_lines) + "\n"

# Write files
(Path(BASE/"codexglue_train.csv")).write_text(binary_train, encoding="utf-8")
(Path(BASE/"codexglue_valid.csv")).write_text(binary_valid, encoding="utf-8")
(Path(BASE/"benchmark_java_multilabel.csv")).write_text(multilabel_csv, encoding="utf-8")

print("Tiny datasets prepared under", str(BASE))
