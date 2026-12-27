#!/usr/bin/env python3
import json, random, math
from pathlib import Path
random.seed(20261226)
out=[]
def add(cat,p): out.append({'id':f'cal:{len(out):03d}','category':cat,'prompt':p})

# --- synthetic math/reasoning problems (34) ---
for i in range(5):
 a=random.randint(2,9); b=random.randint(3,15); x=random.randint(2,12); c=a*x+b
 add('math',f'Solve for x: {a}x + {b} = {c}. Give the result and briefly check it.')
for i in range(4):
 a=random.randint(2,7); b=random.randint(2,9); c=random.randint(1,20)
 add('math',f'Find all real roots of x^2 - {a+b}x + {a*b} = 0. Show the factorization.')
for i in range(4):
 n=random.randint(6,12); k=random.randint(2,min(4,n-1)); v=math.comb(n,k)
 add('math',f'How many ways are there to choose {k} students from a group of {n} students for a committee? Compute the number and explain.')
for i in range(4):
 n=random.randint(20,90); m=random.randint(7,19); a=random.randint(1,m-1)
 add('math',f'Compute {n} modulo {m} and find the multiplicative inverse of {m} modulo {a} if it exists. If it does not exist, say why.')
for i in range(4):
 w=random.randint(4,18); h=random.randint(3,14); d=random.randint(2,9)
 add('math',f'A rectangular box has dimensions {w} cm, {h} cm, and {d} cm. Compute its surface area and volume, with units.')
for i in range(5):
 n=random.randint(12,30); k=random.randint(2,6)
 add('math',f'A sequence is defined by a_1 = {k} and a_n = 2 a_(n-1) + {random.randint(1,5)} for n >= 2. Compute a_{n} and explain the recurrence.')
for i in range(4):
 p=random.choice([1,2,3]); q=random.randint(2,6); r=random.randint(2,6)
 add('math',f'A bag has {p} red, {q} blue, and {r} green marbles. Two are drawn without replacement. What is the probability they have different colors? Simplify.')
for i in range(4):
 a=random.randint(3,9); b=random.randint(3,9); n=random.randint(10,25)
 add('math',f'In how many ways can {n} identical books be distributed among two shelves with at most {a} on the first and at most {b} on the second? Explain the counting carefully.')

# --- instruction/format following (15) ---
topics=['autumn leaves','a small harbor town','the history of paper','why bridges need expansion joints','how a bicycle gear works','the water cycle','a busy train station','the invention of the pencil','a hidden garden','why bread rises']
for i,t in enumerate(topics):
 add('instruction',f'Write exactly three bullet points about {t}. Each bullet must start with "- " and contain at most 15 words.')
titles=['Solar Panels','Remote Work','Urban Gardens','Open Source Software','Public Libraries']
for i,t in enumerate(titles):
 add('instruction',f'Return a compact JSON object with keys "title", "summary", and "tags" (an array of 3 lowercase strings) for the topic "{t}". Output JSON only.')
for i,t in enumerate(['a lighthouse keeper','an astronomer','a translator','a bicycle mechanic','a baker']):
 add('instruction',f'Write a short first-person paragraph in the voice of {t}, using exactly two sentences and no exclamation marks.')

# --- code (12) ---
code_tasks=[
 ('run-length encoding', 'Write a Python function encode_rle(s) that returns a list of (character, count) pairs for consecutive runs. Include a short explanation and fenced python.'),
 ('balanced parentheses', 'Write a Python function is_balanced(s) for a string containing (), [], and {}. Explain the stack invariant and give the code.'),
 ('merge intervals', 'Write a Python function merge_intervals(intervals) that merges overlapping closed integer intervals. Include a short example and code.'),
 ('first occurrence binary search', 'Write a Python function first_ge(nums, target) returning the first index whose value is >= target in a sorted list, or len(nums). Explain the invariant.'),
 ('rotate matrix', 'Write a Python function rotate90(grid) rotating an N x N matrix clockwise in place. Explain the layer loop and give the code.'),
 ('word frequency', 'Write a Python function top_words(text, k) returning the k most common lowercase words tied alphabetically. Include code and one example.'),
 ('valid sudoku row check', 'Write a Python function valid_rows(board) that verifies every row of a 9x9 Sudoku board has digits 1-9 once. Explain briefly and give code.'),
 ('queue with two stacks', 'Write a Python class QueueTwoStacks with push, pop, and peek, and explain amortized time complexity.'),
 ('shortest path grid', 'Write a Python function min_steps(grid, start, goal) using BFS on 4-neighbor walkable cells. Explain the BFS layers.'),
 ('integer square root', 'Write a Python function isqrt_floor(n) using binary search without floats. Explain the bounds and code.'),
 ('interval overlap count', 'Write a Python function count_overlaps(intervals) returning how many pairs overlap. Explain sorting by end time and code.'),
 ('table schema diff', 'Write a Python function missing_columns(old, new) where old and new are lists of column names; return columns in new missing from old in order. Explain and give code.')
]
for i,(name,p) in enumerate(code_tasks): add('code',p)

# --- general/chat (10) ---
gen_topics=['how glaciers shape valleys','why Roman concrete was durable','what makes a proof rigorous','how GPS determines position','the role of fungi in forests','why musical scales differ across cultures','how vaccines train the immune system','the history of the compass','why ocean currents matter for climate','how compilers optimize loops']
for t in gen_topics:
 add('general',f'Explain {t} in two concise paragraphs for a curious adult.')

Path('calibration/prompts.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in out)+'\n')
from collections import Counter
print('prompts',len(out),Counter(x['category'] for x in out))
