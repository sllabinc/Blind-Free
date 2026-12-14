import numpy as np
def read_fits(path):
    with open(path,"rb") as f:
        hdr={}; nblk=0
        while True:
            b=f.read(2880); nblk+=1
            for i in range(0,2880,80):
                c=b[i:i+80].decode("ascii","replace")
                k=c[:8].strip()
                if k=="END": break
                if c[8:10]=="= ":
                    v=c[10:].split("/")[0].strip().strip("'").strip()
                    hdr[k]=v
            else: continue
            break
        nx,ny=int(hdr["NAXIS1"]),int(hdr["NAXIS2"])
        a=np.frombuffer(f.read(nx*ny*2),dtype=">i2").reshape(ny,nx).astype(np.float32)+float(hdr.get("BZERO",0))
    return hdr,a
