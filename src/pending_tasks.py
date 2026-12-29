"""Deduplicate reports by image digest, without editing stored predictions."""
import json
def read(f):return json.loads(f.read_text(encoding='utf8'))
def pending_tasks(store):
    done=store/'review_state.json'
    accepted=read(done) if done.exists() else {}
    groups={}
    for record in sorted(store.glob('*/feedback.json')):
        fb=read(record)
        if fb['ok']:continue
        folder=record.parent
        digest=read(folder/'prediction.json')['snapshot']
        receipt=folder/'delivery.json'
        task=read(receipt).get('task') if receipt.exists() else None
        row=groups.setdefault(digest,dict(id=int(folder.name),task=None,reports=0,errors=0,missing=False,last=''))
        if task:row['task']=task
        row['reports']+=1
        row['last']=max(row['last'],fb['created'])
        row['errors']=max(row['errors'],len(fb['items']))
        row['missing']|=any('漏题' in it['types'] for it in fb['items']) or '漏题' in fb['general']
    # A newer report makes a previously accepted page pending again.
    rows=[r for k,r in groups.items() if k not in accepted or r['last']>accepted[k]]
    return sorted(rows,key=lambda r:(not r['missing'],-r['reports'],-r['errors'],r['last'],r['id']))

