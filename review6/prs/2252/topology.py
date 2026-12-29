import jax,re,os
d=jax.devices(); t=jax._src.lib.xla_client.get_topology_for_devices(d) if hasattr(jax._src.lib.xla_client,"get_topology_for_devices") else d[0].client.get_topology()
s=t.serialize(); print("devices",len(d),"serialized",len(s)); x=re.findall(rb"[ -~]{3,}",s); print("strings",len(x),b" | ".join(x)[:1800]); 
try: print("fingerprint",t.fingerprint() if callable(getattr(t,"fingerprint",None)) else getattr(t,"fingerprint",None))
except Exception as e: print(e)
print([a for a in dir(t) if a[0]!="_"]); b=d[0].client; print("platform",b.platform,"|",b.platform_version)
i=open("/proc/cpuinfo").read().split("\n\n")[0]; print(i[:900]); print(os.cpu_count())
