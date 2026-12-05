import gradio as gr
import pandas as pd
import joblib
from pathlib import Path
base=Path(__file__).resolve().parent
models=joblib.load(base/'models.joblib')
read=lambda name:pd.read_csv(base/'results'/(name+'.csv'),float_precision='round_trip')
data=read('examples'); truth=read('predictions'); table=read('test')
def inspect(key,budget,row,custom,threshold):
    i=int(row)-1
    p=table[(table.model==key)&(table.budget==float(budget)/100)].iloc[0]
    score=models[key].predict_proba(data.iloc[[i]])[0,1]
    cut=threshold if custom else p.cut
    decision='Flag for inspection' if score>=cut else 'No extra flag'
    label='Failed' if truth.failure.iloc[i] else 'Passed'
    rule='Flag nobody' if cut>1 else f'{cut:.6f}'
    return (f'### {decision}\nScore: **{score:.6f}** · Threshold: **{rule}** · Recorded outcome: **{label}**\n\n'
            f'For comparison, the frozen {budget}% policy had validation FPR {p.val_fpr:.1%}, test FPR {p.fpr:.1%}, and caught {int(p.tp)}/17 failures. These aggregate results do not change with the custom slider.')
with gr.Blocks(title='SECOM inspection decisions') as demo:
    gr.Markdown('# Which records should receive extra inspection?\nReplay historical SECOM measurements. Scores rank risk; they are not calibrated probabilities. An unflagged record can still fail. Labels are shown only after scoring.')
    fields=[gr.Dropdown(list(models),value='Forest 40',label='Model and input count (all = 468)'),gr.Radio([5,10,20],value=10,label='Validation false-alarm target (%)'),gr.Slider(1,len(data),value=1,step=1,label='Chronological test record'),gr.Checkbox(label='Override the frozen threshold for this example'),gr.Slider(0,1,value=.10,step=.001,label='Custom threshold (enable override above)')]
    result=gr.Markdown()
    gr.Button('Evaluate record',variant='primary').click(inspect,fields,result)
    demo.load(inspect,fields,result)
if __name__=='__main__': demo.launch()
