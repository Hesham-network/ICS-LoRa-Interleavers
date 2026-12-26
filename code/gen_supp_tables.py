import json, math
W='work/'; O='supp/'
LBL={'OPT-4':'SO-4','OPT-8':'SO-8','EICS':'EICS-style'}
# --- S-IV engine vs MC at 1e-3
t=json.load(open(W+'table4_new.json')); d=json.load(open(W+'gpu_results_part1.json'))
order=['LoRa','ICS','SSK','PS-ICS','SSK-ICS','SSK-PS-ICS','OPT-4','OPT-8','EICS','LC-32','PGL-32','SSK-PGL-16']
rows=[]
for s in order:
    c=[LBL.get(s,s)]
    for sf in (7,10):
        k=[k for k in d if f'|SF{sf}|{s}|eps=0.00|kap=0.0000' in k][0]
        mc=d[k]['req_ebn0_db']; e=t[s][f'SF{sf}']['eng0.001']; u=t[s][f'SF{sf}']['uni0.001']; lo=t[s][f'SF{sf}']['low0.001']
        c+= [str(__import__('decimal').Decimal(str(mc)).quantize(__import__('decimal').Decimal('0.01'),rounding=__import__('decimal').ROUND_HALF_UP)),f'{e:.2f}',f'{u:.2f}',f'${lo:.2f}$',f'${e-mc:+.2f}$'.replace('-0.00','+0.00')]
    rows.append(' & '.join(c)+r' \\')
open(O+'t_engmc.tex','w').write('\n'.join(rows))
# 1e-5
rows=[]
for s in order:
    c=[LBL.get(s,s)]
    for sf in (7,10):
        x=t[s][f'SF{sf}']; c+=[f"${x['low1e-05']:.2f}$",f"{x['eng1e-05']:.2f}",f"{x['uni1e-05']:.2f}"]
    rows.append(' & '.join(c)+r' \\')
open(O+'t_1e5.tex','w').write('\n'.join(rows))
# --- packet validation
P=json.load(open(W+'pktval.json')); rows=[]
for (s,sf,D,st,snr,eta,p,lo,hi,pm) in P:
    rows.append(f'{LBL.get(s,s)} & {sf} & {D} & {st} & {snr:.0f} & {eta:g} & {p:.3f} [{lo:.3f}, {hi:.3f}] & {pm:.3f} & ${pm-p:+.3f}$ \\\\')
open(O+'t_pkt.tex','w').write('\n'.join(rows))
P=json.load(open(W+'pktval_hdr.json')); rows=[]
for (s,sf,D,st,snr,eta,cd,p,lo,hi,pm,po) in P:
    rows.append(f'{LBL.get(s,s)} & {sf} & {D} & {"C" if cd else "U"} & {st} & {snr:.0f} & {eta:g} & {p:.3f} [{lo:.3f}, {hi:.3f}] & {pm:.3f} & ${pm-p:+.3f}$ \\\\')
open(O+'t_pkt_hdr.tex','w').write('\n'.join(rows))
# --- S-VIII sensitivity
S=json.load(open(W+'phase3.json'))
sch=['LoRa','SSK-PS-ICS','EICS','LC-32','PGL-32']
def cell(k):
    v=S[k]['r99_every']; return v
groups=[('alt','Altitude (km)',[400,550,800,1200]),('elev','Max. elevation (°)',[20,30,45,60,90]),('D','Payload $D$ (B)',[10,20,51,100]),('eta','$\\eta$ (20 B)',['0.0','0.01','0.05','0.1','0.25','0.5','1.0']),('eta51','$\\eta$ (51 B)',['0.0','0.01','0.05','0.1','0.25','0.5','1.0'])]
rows=[]
for g,lab,vals in groups:
    rows.append(r'\multicolumn{6}{l}{\emph{'+lab+r'}} \\')
    for x in vals:
        L=cell(f'SENS|{g}|LoRa|{x}')[0]; c=[f'{float(x):g}']
        for s in sch:
            v=cell(f'SENS|{g}|{s}|{x}')
            c.append(f'{v[0]/1e3:.3f}$\\pm${v[1]/1e3:.2f}' + ('' if s=='LoRa' else f' (${(v[0]/L-1)*100:+.1f}$)'))
        rows.append(' & '.join(c)+r' \\')
rows.append(r'\multicolumn{6}{l}{\emph{FHS state not normalized}} \\')
for k,lab in (('fhsraw','20 B'),('fhsraw51','51 B')):
    L=S[f'SENS|{k}|LoRa']['r99_every'][0]; c=[lab]
    for s in sch:
        v=S[f'SENS|{k}|{s}']['r99_every']; c.append(f'{v[0]/1e3:.3f}$\\pm${v[1]/1e3:.2f}'+('' if s=='LoRa' else f' (${(v[0]/L-1)*100:+.1f}$)'))
    rows.append(' & '.join(c)+r' \\')
open(O+'t_sens.tex','w').write('\n'.join(rows))
# --- S-IX full decision table (PGL-32 and SSK-PS-ICS gains, all cases)
B=json.load(open(W+'phase3b.json'))
def v(sf,s,D,eta,th,c,key): return B[f'DEC|SF{sf}|{s}|D{D}|eta{eta}|th{th}|{c}'][key][0]
rows=[]
for key,kl in (('r99_every','1 \\% rule, every'),('r99_rel','1 \\% rule, PER$\\le$0.1'),('hr_every','hourly, every'),('hr_rel','hourly, PER$\\le$0.1')):
    rows.append(r'\midrule\multicolumn{10}{l}{\emph{'+kl+r'}} \\')
    for c in 'uc':
        for D in (20,51):
            for eta in ('0.05','1.0'):
                for th in (90,45):
                    cells=[('unc.' if c=='u' else 'coded'),str(D),eta.rstrip('0').rstrip('.') if eta!='1.0' else '1',f'{th}°']
                    for sf in range(7,13):
                        L=v(sf,'LoRa',D,eta,th,c,key); Pg=v(sf,'PGL-32',D,eta,th,c,key)
                        if L<1e-9 and Pg<1e-9: cells.append('—')
                        elif L<1 or L<0.01*Pg: cells.append('n/a')
                        else:
                            g=(Pg/L-1)*100; cells.append(f'${g:+.0f}$' if abs(g)>=10 else f'${g:+.1f}$')
                    bl=max(v(sf,'LoRa',D,eta,th,c,key) for sf in range(7,13)); bp=max(v(sf,'PGL-32',D,eta,th,c,key) for sf in range(7,13))
                    cells.append(f'${(bp/bl-1)*100:+.1f}$' if bl>0 else '—')
                    rows.append(' & '.join(cells[:4])+' & '+' & '.join(cells[4:])+r' \\')
open(O+'t_dec.tex','w').write('\n'.join(rows))
print('done')
