"""Rebuild the eight-page Team 28 report from measured runs."""
from statistics import mean
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from verify import evaluate, read

runs, scores = evaluate()
twins = read('twin_scores.json')
bench = read('board_check.json')['bench']
c = Canvas('Team28_Smart_Doorbell.pdf', pagesize=(595,842))
c.setTitle('The complete smart doorbell | Team 28')
c.setAuthor('Team 28')
navy='#112d43'
teal='#006e65'
muted='#425b6a'
white='#ffffff'
pale='#e6f4f1'
def rect(x,y,w,h,color):
    c.setFillColor(HexColor(color))
    c.rect(x,y,w,h,fill=1,stroke=0)
def text(x,y,s,size=11,bold=False,color=navy):
    c.setFillColor(HexColor(color))
    c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
    c.drawString(x,y,str(s))
def page(n,title,strap):
    global y
    if n>1:c.showPage()
    rect(0,834,595,8,teal)
    text(44,794,'AI255TBD    /    EDGE AI                                     TEAM 28    /    COURSE PROJECT',10,True,teal)
    text(44,747,title,25,True)
    text(44,720,strap,11,False,muted)
    rect(44,54,507,1,'#bad3d3')
    text(44,34,'ESP32-S3     /     SMART DOORBELL                                      19 DEC 2026',9,True,muted)
    text(514,34,f'0{n} / 08',9,True,teal)
    y=687
def para(s):
    global y
    for line in simpleSplit(s,'Helvetica',11.5,502):
        text(44,y,line,11.5)
        y-=16
    y-=10
def h(s):
    global y
    text(44,y-3,s,14,True,teal)
    y-=25
def table(rows,widths,sz=10):
    global y
    for i,row in enumerate(rows):
        rect(44,y-8,507,24,navy if i==0 else (pale if i%2 else '#f3f7f8'))
        x=51
        for cell,w in zip(row,widths):
            f='Helvetica-Bold' if not i or x==51 else 'Helvetica'
            assert c.stringWidth(str(cell),f,sz)<w-7,(cell,w)
            text(x,y,cell,sz,not i or x==51,white if not i else navy)
            x+=w
        y-=24
    y-=13
def end():
    print('page',c.getPageNumber(),y)
    assert y>=52
def pct(v):return f'{v*100:.1f}%'
def avg(r,k):return mean(x[k] for x in r['hub_replies'])
def latency(r,k):return mean(x['timings_ms'][k] for x in r['hub_replies'])
def label(k):return 'D'+k.replace('_',' ')
def metric(s):return f"{s['correct']}/{s['true']}"
def wakes(s):return s['actions']['per_action']['visitor']['false']
page(1,'The complete smart doorbell','Two classifiers and a six-second decision window on one ESP32-S3')
para('Niharika Pamnani (1RV24CI076)                 Aishni Sharma (1RV24CI112)\nSamiksha Dadarya (1RV24CI107)               Aanvi Agarwal (1RV24CI005)')
h('What changed at the door')
b=sum(wakes(scores[k]) for k in scores if 'baseline' in k)
f=sum(wakes(scores[k]) for k in scores if 'final' in k)
para(f'Raising the gesture threshold from 0.80 to 0.88 changed the false wake count from {b} to {f} across two five-minute streams. We kept the same two 8-bit models in internal SRAM and ran both with ESP-NN SIMD. The trade-off is visible in the matched actions below.')
table([['Board run','Matched','Precision','False wakes','Replies']]+[[label(k),metric(s['actions']),pct(s['actions']['precision']),wakes(s),len(runs[k]['hub_replies'])] for k,s in scores.items()],[120,97,95,112,83])
h('False wakes per five-minute scene')
for k,sc in scores.items():
    n=wakes(sc)
    text(45,y,label(k),10,True)
    rect(150,y-1,65*n,10,teal if 'final' in k else '#91a8b8')
    text(158+65*n,y,n,10,True)
    y-=19
y-=10
h('One visitor from signal to reply')
r=runs['1_final']
para(f"On day one the board recognised a wave at {r['actions'][0]['t']:.2f} s and opened a six-second window. At {r['actions'][1]['t']:.2f} s it recognised 'on' and issued a message request. The hub counted one visitor and passed that count as rings_per_day to the Team 28 battery API. The owner saw the following reply.")
para('"'+r['hub_replies'][1]['reply']+'"')
h('What the experiment establishes')
para('The laptop played synthetic audio and motion over USB at real time. The chip computed features, classified windows and made every door decision. The laptop handled the battery estimate and text. All four scored runs completed with zero missing or corrupt frames. An unseen live day remains a separate test.')
end()

page(2,'From samples to decisions','A 20 ms tick carries 320 signed audio samples and one six-axis motion sample.')
h('Two views of the same visitor')
para('A Hann window covers 30 ms of 16 kHz audio. A 512-point FFT, 40 mel bands, log energy and a cosine transform produce 13 MFCCs. The word network sees 49 frames. The gesture network sees two seconds of 50 Hz accelerometer and gyroscope data. Both advance by 10 ticks and run about five times per second after startup.')
table([['Network','Layers','Float accuracy','QAT8 accuracy'],['Word','637 / 64 / 32 / 6','93.1%','91.7%'],['Gesture','600 / 64 / 32 / 6','93.3%','94.2%']],[105,157,120,125])
h('Why eight bits')
para('In Assignment 3, gesture PTQ2 fell to 48.3% and QAT2 recovered to 90.0%. PTQ8 preserved the 93.3% float result. We used QAT8 for both models to train with rounding noise while retaining the int8 kernel. The word model lost 1.4 percentage points against float, an accepted cost of the shared deployment format.')
para('A scale gives the real value of one integer step. Symmetric weights use max absolute weight divided by 127. Calibration sets input ranges. Each bias uses the product of input and weight scales so it can join the int32 dot product before requantisation. Fake quantisation rounds on the forward pass and passes the gradient straight through on the backward pass.')
h('From probabilities to a command')
para('Two consecutive top labels must clear 0.80 for words or 0.88 for motion. Silence, unknown and idle reset agreement. Cooldowns are one and two seconds respectively. Wave or knock opens the door state for six seconds. Go rings, on or circle requests a message, stop or off cancels, and shake signals urgent. One accepted command closes the window. Tilt toggles do not disturb independently.')
end()

page(3,'Two models in internal SRAM','Warm and cold microseconds per inference from all 18 board_check measurements.')
rows=[['Placement','Kernel','Word warm','Cold','Gesture warm','Cold']]
for place in ['flash','psram','sram']:
 for kernel in ['c','ansi','simd']:
    pair=[next(x for x in bench if x['place']==place and x['kernel']==kernel and x['model']==m) for m in ('word','gesture')]
    rows.append([place,kernel]+[f"{x[t]['avg_us']:.1f}" for x in pair for t in ('warm','cold')])
table(rows,[88,70,93,72,112,72])
h('Why this combination')
para('In SRAM, switching from the scalar C loop to SIMD cut warm word time by 5.47x and gesture time by 5.72x. ESP-NN uses vector instructions for hidden layers. The output layer remains scalar. Integer multipliers and shifts can round differently from the twin. Flash and external PSRAM depend on cache and bus traffic. Cold timings here were close to warm timings, so the eviction sweep alone does not establish a large cold penalty.')
h('What fits')
para('The two weight and bias arrays total 84,464 B. The aligned SRAM copies reserve another 96 B each. INFO reported 219,168 B free after startup, before opening the feature pipeline. The original weights remain in flash. A 262,144 B eviction buffer in PSRAM is for benchmarking.')
para('Two-bit storage would pack four codes per byte. The 83,648 weights could occupy 20,912 B plus 816 B of int32 biases. This build stores a byte per weight even at two bits. Unpacking and sign mapping would cost time and temporary space unless the kernel consumed packed weights directly.')
end()
page(4,'Where the processor time goes','Day two, final firmware. Shares use 300 seconds of stream time as the denominator.')
r=runs['2_final']
s=r['summary']
busy=s['busy_total_us']
counts=[s['feat_frames'],s['word_runs'],s['gest_runs'],s['word_runs']+s['gest_runs'],s['events']+s['actions'],s['frames_ok']]
times=[s[k+'_total_us'] for k in ('feat','word','gest','detect','send')]
times.append(busy-sum(times))
rows=[['Board stage','Main storage (B)','us / call','Calls / s','CPU share','Extra J']]
for name,mem,t,n in zip(['MFCC','Word','Gesture','Detection','Send','Framing'],['52,452 heap','46,060 SRAM','43,544 SRAM','44 SRAM','27 stack*','23,565 RAM'],times,counts):
    rows.append([name,mem,f'{t/n:.2f}',f'{n/300:.2f}',f'{t/3e6:.4f}%',f'{t*0.06039/1e6:.5f}'])
rows.append(['Total busy','shared buffers',f'{busy/1e6:.2f} s','per day',pct(busy/3e8),f'{busy*0.06039/1e6:.3f}'])
table(rows,[92,119,78,70,82,66],9.5)
h('Memory accounting')
para('Storage is a source-level estimate of main buffers. MFCC heap arrays hold 13,113 floats and the audio staging buffer adds 1,920 B. Model rows include allocated weight blocks and float windows. Shared int8 activations add 2,048 B. Each model reserves 48 B for multiplier and shift arrays. Normalisation and scale constants add 120 B for words and 64 B for motion in flash.')
para('Two detector states and the door use 44 B, plus 36 B of settings. *Sending counts the largest event payload, header and CRC. Framing includes 16,384 B RX, 4,096 B TX, a 2,061 B parser and 1,024 B CRC table. The residual includes buffer work and timing overhead. Counts use input frames for framing and one send per event or action. Heap placement depends on the allocator.')
h('Laptop and link')
para(f"USB carried {s['bytes_in']:,} B in and {s['bytes_out']:,} B of event and action frames out. The A1 server used 5,124 B of float weights and biases. Battery HTTP calls averaged {latency(r,'battery'):.2f} ms and template assembly {latency(r,'reply'):.5f} ms per decision. The longest reply was {max(len(x['reply'].encode()) for x in r['hub_replies'])} UTF-8 bytes. These memory figures exclude Python runtime overhead.")
para('Framing dominated the measured budget. The residual includes the cost of many small USB reads, CRC work and window maintenance. It is not a direct CRC benchmark. Even with zero model time, the board would still spend much of the day receiving packets and computing features.')
end()

page(5,'Energy and battery life','Estimated chip energy for each five-minute stream, with the radios off at 240 MHz.')
h('A constant baseline plus incremental work')
para('Espressif gives 47.6 mA for dual-core WAITI and 65.9 mA for one core running 32-bit data accesses with the other idle, with peripheral clocks enabled. At 3.3 V these give 0.15708 W and 0.21747 W. We use those as proxies for waiting and busy time. The firmware polls USB and never enters deep sleep. Actual waiting current and SIMD load may differ.')
para('Energy = 0.15708 W x 300 s + 0.06039 W x busy seconds. Waiting contributes 47.124 J across the whole interval. Each stage adds only the power difference during its busy time. The AI column includes features and both neural networks.')
rows=[['Run','Busy s','Extra J','AI J','Total J','Last A1 days']]
for k,r in runs.items():
    s=r['summary']
    btime=s['busy_total_us']/1e6
    ai=sum(s[m+'_total_us'] for m in ('feat','word','gest'))/1e6
    rows.append([label(k),f'{btime:.2f}',f'{.06039*btime:.3f}',f'{.06039*ai:.3f}',f'{47.124+.06039*btime:.3f}',r['hub_replies'][-1]['days_left']])
table(rows,[114,70,72,69,72,110])
h('What the battery model can see')
para('A1 sees voltage, temperature, visitor count, RSSI and age. Each detected visitor increments rings_per_day. Fewer false wakes can therefore change the last estimate even on identical input. Faster SIMD reduces compute energy without changing that feature. On hardware, longer processing and more notifications draw charge. A1 cannot isolate their cost. Its output is a prediction for a compressed day, not an extrapolation of five USB minutes.')
para('The estimate covers the chip only. It excludes external memories, regulator losses, the laptop and any real notification network. A current trace would be needed to validate it.')
text(44,y,'Source: Espressif ESP32-S3 Series Datasheet v2.2, Table 5-9, pp. 67-68, Typ 2.',10,True,teal)
c.linkURL('https://documentation.espressif.com/esp32-s3_datasheet_en.pdf#page=67',(44,y-3,550,y+13))
end()

page(6,'What changed on the stream','Each recall / precision pair is a percentage. Delays cover correctly matched actions.')
def rp(x):return f"{100*x['recall']:.1f} / {100*x['precision']:.1f}"
for src,ss in [('ESP32-S3 with SIMD',scores),('Laptop twin with C arithmetic',twins)]:
    h(src)
    table([['Run','Word R / P','Motion R / P','Action R / P','FW/h','Delay s']]+[[label(k)]+[rp(s[q]) for q in ('word','gesture','actions')]+[s['false_wakes_per_hour'],s['actions']['latency_avg_s']] for k,s in ss.items()],[98,94,94,94,61,66],9.5)
h('An operating point chosen on day one')
para('We swept gesture confidence with two confirmations fixed. From 0.86 through 0.89 the day-one twin kept 30 correct actions and two false wakes. We chose 0.88 inside this range to reduce interruptions. We froze the models and settings before opening day two. A false wake per five minutes counts as 12 per streamed hour (FW/h).')
for day in [1,2]:
    base,final=[scores[f'{day}_{tag}'] for tag in ('baseline','final')]
    para(f"Day {day} board results: false wakes went from {wakes(base)} to {wakes(final)}. Matched actions went from {base['actions']['correct']} to {final['actions']['correct']} of {final['actions']['true']}. One action moves recall by {100/final['actions']['true']:.1f} points. These short scenes cannot establish a population error rate.")
h('Where precision hides a problem')
para('The day-two final run produced just one of five expected rings. Two lost rings followed missed visitor wake-ups at 160.784 and 286.697 s. High precision means the actions issued were usually right. It says little about the visitors who heard nothing.')
end()
page(7,'Three missed decisions','Day-one board errors, investigated by replaying the same windows on the twin.')
h('01   A single strong prediction was insufficient')
para("At 37.448 s the correct command was go. A wave had already opened the door state. The twin gave go 0.938 at 37.59 s, then switched to stop at 37.79 s. Without two qualifying go windows the board produced no ring. Accepting one peak would increase exposure to chatter.")
h('02   An early miss suppressed a later message')
para('The knock at 151.304 s did not wake the board. The twin alternated between tilt and shake during the motion. The following circle at 154.540 s had strong support, but a circle while asleep cannot request a message. A wake failure therefore costs two action matches.')
h('03   A confident error survived thresholding')
para('The tilt at 163.767 s should have toggled do not disturb. The twin gave tilt only 0.731 and 0.765 at 164.6 and 164.8 s. Later windows favoured knock above 0.99 twice. This explains a false visitor at 165.8 s and why a higher threshold alone cannot fix the state. Twin probabilities are diagnostic, as the board reports accepted labels only.')
h('Delivery and timing')
table([['Run','Word s','Motion s','Hub mean ms','Max ms','Peak lag ms']]+[[label(k),scores[k]['word']['latency_avg_s'],scores[k]['gesture']['latency_avg_s'],f"{avg(r,'from_board_ms'):.1f}",max(x['from_board_ms'] for x in r['hub_replies']),round(r['laptop']['late_max_s']*1000)] for k,r in runs.items()],[104,68,75,96,72,92],9.5)
para('Isolated clips start aligned. Sliding windows can contain a partial gesture or two overlapping sounds. Confirmation and cooldown also delay or suppress detections. The hub timer starts when the laptop receives the decision and includes queueing. USB transit before receipt is unmeasured. Peak scheduling lag did not lose samples. Scoring uses stream time.')
end()

page(8,'Limits and responsible use','What the owner can trust, what can fail and how the team checked the system.')
h('Missed visitors and false urgent alerts')
urgent=scores['2_final']['actions']['per_action']['urgent']
para(f"A missed urgent visitor could leave someone waiting for help. A false urgent alert can alarm the owner or prompt an unsafe response. Day two matched {metric(urgent)} urgent actions with {urgent['false']} false urgent calls. We require a prior wake and repeated motion evidence. Urgent bypasses do not disturb, but the wording asks the owner to check. A real installation needs an accessible physical fallback.")
h('Private signals still leave metadata')
s=runs['2_final']['summary']
para(f"Five minutes of raw audio alone would expose 9,600,000 bytes of conversations. The board instead returned {s['bytes_out']:,} bytes of labels and decisions before its summary. This prevents audio replay for debugging and hides subtle context. Event times can still reveal routines. Keep logs local, restrict access and expire them after evaluation.")
h('Bounded replies and realistic coverage')
para('The hub uses fixed templates with an approximate battery estimate. It cannot claim it identified someone, recorded a message or contacted emergency services. A held ring or message stays in the log. A missed tilt can leave the wrong state active. An isolated hub test confirmed that urgent bypasses DND and a second toggle restores rings.')
para('Synthetic data does not cover all accents, speech impairments, quiet voices, limited mobility or sensor orientations. Test with consenting users across these groups, compare missed and false alerts separately, and keep a non-gesture way to ring.')
h('Engineering and LLM log')
para('We asked Codex to integrate Team 28 code, run the ESP32 tests and prepare the evaluation. Its initial assumption that stock USB transfers would work failed. INFO was truncated and the demo timed out. Larger USB buffers and paced 64-byte writes passed the four full runs. A later 12-second rehearsal timed out. A 20-second retry passed. We excluded all short tests from scoring.')
para('Reproduction used Python 3.13, NumPy 2.3.5, PyTorch 2.11 and Arduino ESP32 3.3.13. Exact local package versions are in requirements-team28.txt. The notebook, raw board JSON and verify.py provide the evidence for this report.')
end()
c.save()
