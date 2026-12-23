import math

def cosine_similarity(a,b):
    if len(a) !=len(b):
        raise ValueError("向量维度不一样")
    dot = 0
    norm_a = 0
    norm_b = 0
    for x,y in zip(a,b):
        dot +=x*y
        norm_a += x**2
        norm_b += y**2
    norm_a = math.sqrt(norm_a) 
    norm_b = math.sqrt(norm_b)   
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot/(norm_a*norm_b)