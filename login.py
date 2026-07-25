# login=5040215848
# password="B@6cBqJo"
# server="MetaQuotes-Demo"

# '''login=212245239
# password="8184870011@Aa"
# server="Exness-MT5Real28"'''

cgpa = 0
tot_cred = 0
sem = 1
while sem < 7:
    sgpa = 0
    cred = 0
    res = list(map(int,input().split()))
    for i in range(1,len(res),2) :
        sgpa += res[i-1]*res[i]
        cgpa += res[i-1]*res[i]
        cred += res[i-1]
        tot_cred += res[i-1]
    print("sem :",sem,"\nsgpa :",sgpa/cred,"\nsem cred :",cred,"\ncgpa :",cgpa/tot_cred)
    sem += 1

while True :
    check = bool(input())
    if not check :
        break
    sgpa = cgpa
    cred = tot_cred
    res = list(map(int,input().split()))
    for i in range(1,len(res),2) :
        sgpa += res[i-1]*res[i]
        cred += res[i-1]
    print("sem :",sem,"\ncgpa :",sgpa/cred,"\nsem cred :",cred)