#!/usr/bin/env python3
import json, random, math
from pathlib import Path
random.seed(260126)
out=[]
def add(cat,p): out.append({'id':f'cal2:{len(out):03d}','category':cat,'prompt':p})
# harder synthetic multi-step math (30)
for i in range(5):
 a=random.randint(3,9); b=random.randint(2,8); n=random.randint(4,9)
 add('math',f'Find the remainder when 3^{n} + {a}*2^{n} is divided by {a*b+1}. Show the modular arithmetic carefully.')
for i in range(5):
 n=random.randint(7,14); k=random.randint(3,min(5,n-1))
 add('math',f'Compute the coefficient of x^{k} in (1 + 2x + 3x^2)^{n}. Explain the combinatorial expansion.')
for i in range(5):
 n=random.randint(5,12); k=random.randint(2,min(4,n-1))
 add('math',f'How many binary strings of length {n} contain exactly {k} occurrences of "11" with overlaps counted separately? Show a recurrence or case split.')
for i in range(5):
 p=random.randint(2,5); q=random.randint(3,8); r=random.randint(2,6)
 add('math',f'An urn has {p} red, {q} blue and {r} green balls. Balls are drawn without replacement until the first red ball. What is the expected number of draws? Show the tail-sum calculation.')
for i in range(5):
 a=random.randint(4,11); b=random.randint(3,9); c=random.randint(2,8)
 add('math',f'A right triangle has legs of lengths {a} and {b}. A rectangle with one corner at the right angle and the opposite corner on the hypotenuse is inscribed. Find the maximum possible area of the rectangle and prove it.')
for i in range(5):
 m=random.randint(4,9); n=random.randint(4,9)
 add('math',f'Let f(n) be the number of ordered pairs (a,b) of positive integers with a+b <= {m*n} and gcd(a,b)=1. Derive a formula in terms of Euler phi and compute an approximate value for the specific bound.')
# long-form instructions (8)
for i,t in enumerate(['the rules of a made-up card game','a field guide to clouds','a manual for assembling a bookshelf','a travel plan for a rainy weekend','a guide to evaluating historical sources','an explanation of how elections are audited','a recipe for a simple soup','a plan for training a puppy']):
 add('instruction',f'Write a detailed guide to {t}. Use exactly five numbered sections. Each section must contain at least two sentences. Do not use the word "very".')
# code/algorithm (8)
ct=[
 ('Write a Python function to find the length of the longest increasing subsequence of an integer list using patience sorting. Explain the tails array invariant and give code.'),
 ('Write a Python function that finds all strongly connected components of a directed graph using Tarjan or Kosaraju. Explain the algorithm and give code.'),
 ('Write a Python function that solves the 0/1 knapsack problem and reconstructs one optimal subset. Explain the DP and complexity.'),
 ('Write a Python function to parse a simplified arithmetic expression with + - * / and parentheses using a shunting-yard or recursive descent parser. Include code.'),
 ('Write a C++ function for Dijkstra shortest paths on a graph with positive weights and explain the priority queue invariants.'),
 ('Write a Python function to check whether two strings are anagrams with O(n) time and O(1) extra space considerations; state assumptions.'),
 ('Write a Python function to compute the convex hull of a point set using Andrew monotone chain. Explain orientation and collinear handling.'),
 ('Write a Python function that performs a topological sort of a DAG and reports a cycle if one exists. Explain the indegree invariant.')]
for p in ct: add('code',p)
# logic/planning (4)
for i,t in enumerate(['a small library that needs to reopen safely','a group project with conflicting schedules','a garden with limited water','a museum exhibit with a tight budget']):
 add('logic',f'Develop a detailed plan for {t}. Identify constraints, consider at least two alternatives, and explain the tradeoffs in a structured response.')
Path('calibration/prompts2.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in out)+'\n')
from collections import Counter
print('prompts2',len(out),Counter(x['category'] for x in out))
