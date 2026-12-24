import { useEffect, useMemo, useRef, useState } from 'react';
import L from 'leaflet';
import { Download, LocateFixed, Search } from 'lucide-react';
import sites from './sites.json';
import './public-map.css';

type Site = typeof sites[number];
const colors: Record<string,string> = {A:'#2ed291', B:'#ffc554', C:'#98bcea'};
const photos: Record<string,string> = {
  'CHG-0012':'Stadium', 'CHG-0009':'Sports complex', 'CHG-0003':'City block', 'CHG-0010':'Stadium surroundings',
};
const repo = 'https://github.com/Abdulbosit1215/cosmonova-construction-review';
const position = (s:Site): L.LatLngTuple => [s.lat, s.lon];

function MapView({matches, current, choose}: {matches:Site[], current?:Site, choose:(s:Site)=>void}) {
  const container = useRef<HTMLDivElement>(null);
  const map = useRef<L.Map | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  useEffect(() => {
    const m = L.map(container.current!,{preferCanvas:true, scrollWheelZoom:false, maxZoom:18});
    map.current = m;
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{
      attribution:'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).on('tileerror',()=>setUnavailable(true)).on('tileload',()=>setUnavailable(false)).addTo(m);
    const ro = new ResizeObserver(()=>m.invalidateSize());
    ro.observe(container.current!);
    return ()=>{ro.disconnect(); m.remove(); map.current=null;};
  },[]);
  useEffect(()=>{
    const m=map.current!;
    const group=L.layerGroup().addTo(m);
    m.fitBounds((matches.length ? matches : sites).map(position),{padding:[24,24],maxZoom:15,animate:false});
    for (const site of matches) {
      L.circleMarker(position(site),{radius:4,weight:1,color:'#101b26',fillColor:colors[site.tier],fillOpacity:.86})
        .bindTooltip(site.id + ' · ' + site.kind).on('click',()=>choose(site)).addTo(group);
    }
    return ()=>{group.remove();};
  },[matches,choose]);
  useEffect(()=>{
    if(!current)return;
    const m=map.current!;
    const marker=L.circleMarker(position(current),{radius:10,color:'white',weight:3,fillColor:'#0b1922',fillOpacity:.45,interactive:false})
      .bindTooltip(current.id,{permanent:true,direction:'top',offset:[0,-12]}).addTo(m);
    if(!m.getBounds().contains(position(current))) m.panTo(position(current));
    return ()=>{marker.remove();};
  },[current,matches]);
  return <div className="geo">
    <div ref={container} aria-label="New Tashkent site locations" className="geocanvas"/>
    <button className="full" onClick={()=>map.current?.fitBounds(sites.map(position),{padding:[24,24]})}>Full extent</button>
    {current && <button className="zoom" onClick={()=>map.current?.setView(position(current),16)}><LocateFixed size={17}/> Zoom to site</button>}
    {unavailable && <span className="warning">Street tiles unavailable. The site locations still work.</span>}
  </div>;
}

export default function PublicMap(){
  const [tier,setTier]=useState('All');
  const [query,setQuery]=useState('');
  const [max,setMax]=useState(50);
  const [pick,setPick]=useState<Site>(()=>sites.find(s=>s.id===location.hash.slice(1)) || sites.find(s=>s.id==='CHG-0012')!);
  const matches=useMemo(()=>sites.filter(s=>(tier==='All'||tier===s.tier) &&
    [s.id,s.kind,photos[s.id]||''].join(' ').toLowerCase().includes(query.toLowerCase().trim())),[query,tier]);
  const current = matches.includes(pick) ? pick : matches[0];
  const [split,setSplit]=useState(50);
  useEffect(()=>{setMax(50);},[query,tier]);
  useEffect(()=>{history.replaceState(null,'',location.pathname+location.search+(current?'#'+current.id:''));},[current]);
  return <main className="review">
    <header><img width="44" alt="" src="/brand/favicon-64.png"/><h1>COSMONOVA <span>New Tashkent</span></h1>
      <a href={repo+'#results'}>Method</a><a href={repo+'/raw/main/outputs/review_queue.csv'}><Download size={15}/> CSV</a></header>
    <aside>
      <h2>Review queue</h2>
      <label className="search"><Search size={16}/><input type="search" placeholder="Site ID or change type" aria-label="Find sites" value={query} onChange={e=>setQuery(e.target.value)}/></label>
      <nav aria-label="Filter priority tier">{['All','A','B','C'].map(t=><button key={t} aria-pressed={tier===t} onClick={()=>setTier(t)}>{t!=='All'&&<i style={{background:colors[t]}}/>}{t}</button>)}</nav>
      <p role="status">{matches.length.toLocaleString('en-US')} sites · Ranked by priority</p>
      <div className="list" key={query+tier}>{matches.slice(0,max).map(s=>
        <button key={s.id} aria-pressed={current===s} onClick={()=>setPick(s)}>
          <b style={{color:colors[s.tier]}}>{s.tier}</b><span>{s.id}<small>{photos[s.id]||s.kind}</small></span>
          <span>{s.ha.toFixed(2)} ha</span>
        </button>)}
        {max<matches.length&&<button onClick={()=>setMax(max+50)}>Show more sites</button>}
        {!matches.length&&<button onClick={()=>{setQuery('');setTier('All');}}>Clear filters</button>}
      </div>
    </aside>
    <MapView matches={matches} current={current} choose={setPick}/>
    <section>
      <p>Sentinel-2 · Saved analysis</p>
      {current ? <>
        <h2>{photos[current.id]||current.kind}</h2>
        <p>{current.id} · Rank {current.rank} · Tier {current.tier}</p>
        {photos[current.id] && <>
          <div className="pair">
            <img alt="August 2023" src={'/sites/'+current.id+'-2023.jpg'}/>
            <img alt="August 2025" style={{clipPath:'inset(0 0 0 '+split+'%)'}} src={'/sites/'+current.id+'-2025.jpg'}/>
            <span style={{left:split+'%'}}/><b>2023</b><b>2025</b>
            <input aria-label="Compare August 2023 and August 2025" value={split} type="range" onChange={e=>setSplit(+e.target.value)}/>
          </div><small>Drag to compare. Contains modified Copernicus Sentinel data (2023 and 2025).</small></>}
        <dl><dt>Change</dt><dd>{current.kind}</dd><dt>Area</dt><dd>{current.ha.toFixed(2)} ha</dd><dt>Location</dt><dd>{current.lat.toFixed(4)}° N, {current.lon.toFixed(4)}° E</dd></dl>
      </> : <h2>No matching sites</h2>}
      <h3>Compare images</h3>
      <div className="spots">{Object.entries(photos).map(([id,title])=><button key={id} onClick={()=>{setTier('All');setQuery('');setPick(sites.find(s=>s.id===id)!);}}>{title}</button>)}</div>
      <p>We compared August 2023 with August 2025 across 527 km². These changes need human review. They do not establish legal status.</p>
    </section>
  </main>;
}
