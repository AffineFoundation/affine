"""Relative training incentives at finalized block boundaries, independent of issuance."""
def share_history(samples):
    lines={}
    previous={}
    for block,stamp,rows in samples:
        total=sum(weight for uid,key,weight in rows)
        if total<=0:
            raise ValueError("missing training incentive distribution")
        current={(uid,key):100*weight/total for uid,key,weight in rows if weight}
        for uid,key in sorted(previous.keys()|current.keys()):
            pct=current.get((uid,key),0)
            # Record every epoch sample for a UID that holds incentive, not only
            # changes, so the newest point shows the latest settled epoch even
            # while the distribution is unchanged (carryover weights).
            if pct or previous.get((uid,key))!=pct:
                line=lines.setdefault((uid,key),dict(uid=uid,key=key,points=[]))
                line['points'].append([stamp,pct,block])
        previous=current
    return list(lines.values())
