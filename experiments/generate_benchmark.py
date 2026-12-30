import csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model_manager import generate_response

GROUPS = {
'factual': '''What is the capital of Japan?
Which organ pumps blood around the body?
What is photosynthesis?
Who wrote Pride and Prejudice?
What is the chemical symbol for sodium?
Why does the sky appear blue?
What causes ocean tides?
How do vaccines train the immune system?
Distinguish weather from climate.
Why do seasons occur on Earth?
Explain how a transistor acts as a switch.
Why does ice float on liquid water?
What distinguishes RNA from DNA?
Explain why antibiotics do not treat viral infections.
How does a heat pump transfer heat against a temperature gradient?
Explain the role of the central bank in controlling inflation and one limitation.
Why do satellites in low Earth orbit gradually lose altitude?
Explain how genetic drift differs from natural selection in small populations.
How do gravitational lensing observations provide evidence for dark matter?
Explain why ocean acidification affects shell-forming organisms.''',
'arithmetic': '''17 + 28
84 / 7
What is 15 percent of 240?
Convert 3.5 kilometers to meters.
Find the area of a rectangle measuring 8 cm by 13 cm.
Calculate the mean of 4, 7, 9 and 12.
Solve 3x + 7 = 22.
Convert 0.375 to a fraction in simplest form.
A train travels 180 km in 2.5 hours. Find its average speed.
Find the compound interest on 1000 at 5 percent annually for two years.
Solve x squared minus 5x plus 6 equals zero.
Find the probability of exactly two heads in three fair coin tosses.
Find the determinant of the matrix [[3,2],[5,4]].
Differentiate x squared times sin(x).
Evaluate the integral of 2x from 1 to 4.
Find the population variance of 2, 4, 6, 8.
A test has sensitivity 90 percent and specificity 95 percent. Prevalence is 2 percent. Find the probability of disease given a positive test.
Find the eigenvalues of [[4,1],[2,3]].
Find the maximum area of a rectangle with perimeter 40 using calculus.
Solve the recurrence T(n)=2T(n/2)+n for powers of two, with T(1)=1.''',
'reasoning': '''All roses are flowers. Some flowers fade quickly. Must some roses fade quickly?
What comes next: 2, 4, 8, 16?
If today is Tuesday, what day is it in ten days?
Maya is older than Ravi, and Ravi is older than Lee. Who is youngest?
A box contains only red and blue balls. How many must you draw to guarantee two of the same color?
If A implies B and B is false, what can you conclude about A?
Three people shake hands once with each other. How many handshakes occur?
A farmer has 17 sheep and all but 9 leave. How many remain?
A meeting must occur after Monday and before Thursday, but not Wednesday. When is it?
Find the missing number: 1, 4, 9, 16, 25, ?
Two fair dice are rolled. Given their sum is 8, what is the probability one die is 3?
A task takes A 6 hours and B 3 hours. How long together at constant rates?
Explain why correlation between ice cream sales and drowning does not establish causation.
A says B is lying; B says both are lying. Assuming each always lies or always tells truth, determine their types.
Schedule tasks A, B, C, D where A precedes C, B precedes C and D follows C. List all valid orders.
A bag contains 3 red and 2 blue balls. Find the probability of drawing two red without replacement.
Explain how selection bias could invalidate a survey of student satisfaction conducted only among volunteers.
You have 8 identical-looking coins, one heavier. Explain how to identify it in two balance-scale weighings.
Given a directed graph with edges A to B, B to C, C to A and C to D, identify strongly connected components and justify.
A company observes higher productivity among remote workers. Propose a study to distinguish causal effects from self-selection.''',
'coding': '''Write Python code to print Hello World.
Write a Python function that returns the square of a number.
Write a SQL query selecting all rows from a table named students.
Reverse a string in Python.
Write a C program that adds two integers.
Write Python code to count vowels in a string.
Write a function to test whether an integer is prime.
Remove duplicates from a Python list while preserving order.
Write SQL to count employees per department in employees(department, id).
Implement binary search in Python and state its complexity.
Write Python code to check balanced parentheses including brackets and braces.
Implement merge sort in Python.
Write SQL to find customers with no orders using customers(id) and orders(customer_id).
Implement breadth-first search for an adjacency-list graph in Python.
Write a Python function to find the longest substring without repeated characters.
Explain and fix the mutable default argument bug in def add(x, items=[]): items.append(x); return items.
Implement an LRU cache with O(1) get and put using Python standard library.
Write a thread-safe bounded queue in Python using a condition variable.
Write SQL using a window function to return the second-highest distinct salary per department.
Implement Dijkstra's algorithm in Python for nonnegative weighted graphs, handling unreachable nodes.''',
'creative': '''Write a two-line poem about rain.
Suggest three names for a fictional bakery.
Write a friendly birthday wish for a classmate.
Create a slogan for a reusable water bottle.
Describe a sunset in one sentence without using the word beautiful.
Write a four-line rhyme about a curious cat.
Write a polite email declining a meeting invitation.
Invent a short dialogue between a robot and a gardener.
Write a product description for a solar-powered lantern in under 60 words.
Create a short story opening set in an abandoned railway station.
Write a 70-word story ending with the sentence: The door was never locked.
Write a persuasive paragraph encouraging students to use public transport without making up statistics.
Describe a busy market using sound and smell but no visual details.
Write a short mystery with a clue introduced in the first sentence and explained at the end.
Write a dialogue where two characters disagree respectfully about a difficult decision.
Create a six-line poem whose lines begin with the letters S, T, A, R, T, S respectively.
Write a brief scene in which an unreliable narrator contradicts their own account twice.
Write a short science-fiction story with a clear conflict, resolution and no more than 120 words.
Write two contrasting advertisements for the same fictional bicycle, one aimed at commuters and one at adventure riders.
Write a short story about forgiveness without using the words forgive, sorry or apology.'''}

def main():
    data = ROOT / 'data'; data.mkdir(exist_ok=True)
    rows = [{'query_id':f'Q{i:03}', 'category':cat,'query':q} for i,(cat,q) in enumerate(((c,q) for c,qs in GROUPS.items() for q in qs.splitlines()),1)]
    assert len(rows)==100 and len({r['query'] for r in rows})==100
    fields=list(rows[0]); path=data/'benchmark_queries.csv'
    if path.exists():
        with path.open(encoding='utf-8',newline='') as f: assert list(csv.DictReader(f))==rows, 'Existing benchmark differs; do not overwrite.'
    else:
        with path.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    raw=data/'benchmark_raw.csv'; rawfields=fields+['route','response','seconds','new_tokens','hit_cap','load_seconds','total_seconds','seed']
    done={}
    if raw.exists():
        with raw.open(encoding='utf-8',newline='') as f:
            for r in csv.DictReader(f): done[(r['query_id'],r['route'])]=r
    with raw.open('a',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rawfields)
        if f.tell()==0: w.writeheader()
        for route in ('SMALL','MEDIUM'):
            for r in rows:
                key=(r['query_id'],route)
                if key in done:
                    assert done[key]['query']==r['query'], 'Existing output query mismatch'
                    continue
                s=generate_response(r['query'],route,max_new_tokens=200,return_stats=True,seed=42)
                record={**r,**{k:s[k] for k in rawfields if k not in r}}
                w.writerow(record); f.flush(); done[key]=record
                print(f"{route} {r['query_id']} complete ({len(done)}/200)",flush=True)
    out=data/'benchmark_for_labeling.csv'
    if out.exists():
        print('Existing labeling file preserved.'); return
    cols=fields+['response_small','response_time_small','response_medium','response_time_medium','small_sufficient_A','small_sufficient_B','small_sufficient']
    with out.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
        for r in rows:
            a=done[(r['query_id'],'SMALL')]; b=done[(r['query_id'],'MEDIUM')]
            w.writerow({**r,'response_small':a['response'],'response_time_small':a['seconds'],'response_medium':b['response'],'response_time_medium':b['seconds']})
    print('Finished:',out)
if __name__=='__main__': main()
