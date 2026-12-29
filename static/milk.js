const sliders = Array.from({length:6},(_,i) => document.getElementById('slider'+(i+1)));
const defaults = sliders.map(s=>s.value);
const result = document.getElementById('result');
const predictButton = document.getElementById('checkMilkBtn');
function update(){sliders.forEach((s,i)=>document.getElementById('value'+(i+1)).textContent=s.value);}
sliders.forEach(s=>s.addEventListener('input',update));
document.getElementById('resetBtn').addEventListener('click',()=>{
  sliders.forEach((s,i)=>s.value=defaults[i]);update();result.textContent='N/A';
});
predictButton.addEventListener('click',async()=>{
  predictButton.disabled=true;result.textContent='預測中…';
  try {
    const [Temperature,Taste,Odor,Fat,Turbidity,Colour]=sliders.map(s=>Number(s.value));
    const response=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({Temperature,Taste,Odor,Fat,Turbidity,Colour})});
    const data=await response.json();
    if(!response.ok)throw new Error('請檢查輸入後重試');
    result.textContent='預測結果: '+data.prediction;
  } catch(e){result.textContent='錯誤: '+e.message;}
  finally{predictButton.disabled=false;}
});
update();
