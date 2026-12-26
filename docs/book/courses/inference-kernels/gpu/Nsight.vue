<script setup>
import { computed, ref } from 'vue'
import systems from './systems.png'
import compute from './compute.png'
import './panels.css'

const props = defineProps({ tool: { type:String, required:true } })
const page = computed(()=>props.tool==='systems' ? {
  alt:'Nsight Systems 的 Timeline View，分别展开线程和 CUDA HW，显示两组调用与核函数',
  src:systems,w:1366,h:410,steps:[
    ['主机标记',613,315,591,26,'在 Threads 下展开 python 线程。这里的 NVTX 由主机代码划出，两个灰框分别持续 462.043 和 304.244 微秒。'],
    ['CUDA API',380,339,874,26,'同一线程的 CUDA API 行里，最左边的长绿块是标记前的流同步。第二个灰框下也有一块很长的绿色区间。悬停可辨认调用名。'],
    ['设备内核',36,159,1208,25,'在 CUDA HW 下展开 Kernels，找到 row_sum 一行的两组蓝条。单击某一次启动，沿关联关系核对主机调用。'],
    ['设备上的 NVTX',724,253,487,29,'CUDA HW 下也有 NVTX 行。这里显示从关联设备工作开始到结束的跨度，包含内核之间的间隔。第一组只有 276.724 微秒，不能代替主机标记。'],
    ['采集警告',1186,55,170,30,'点击右上角链接可查看 Diagnostics Summary。这次用驱动兼容库采集，工具也提示事件可能不全。先复核数量和配对，再决定能回答什么。']
  ]
} : {
  alt:'Nsight Compute 的 Details 页，显示错位行归约一次启动的六个硬件计数',
  src:compute,w:1110,h:418,steps:[
    ['选择结果',12,81,344,78,'从 Summary 双击目标，进入 Details。核对 Result 中的 row_sum、网格 (8,1,1) 和块 (32,1,1)。两种地址的内核名相同，另需对照采集命令。'],
    ['全局加载请求',557,223,529,22,'在 Command line profiler metrics 下找到结尾为 op_ld 的 requests。这一列读出 72 次全局加载请求，包含行长。'],
    ['请求的扇区',24,244,533,21,'左列第二行是相同范围的 sectors，数值 328。右侧与它并排的 272 已经是 L2 的读扇区。'],
    ['L2 查找',557,244,529,43,'L2 的读扇区共 272，未命中 258。左列最下方是命中 14。先用加法确认三者范围相符。'],
    ['显存字节',24,223,533,22,'左上角的 145.02 Kbyte 已缩放并取舍了小数。导出时设置 --print-units base 可恢复 145024 字节。']
  ]
})
const pos = ref(0)
const step = computed(()=>page.value.steps[pos.value])
// The report stays at its native resolution in the second, scrollable view.
const detail = computed(()=>{
  const [,x,y,w,h]=step.value
  const pad=8
  return {width:(w+2*pad)+'px',height:(h+2*pad)+'px',backgroundImage:'url("'+page.value.src+'")',backgroundPosition:(pad-x)+'px '+(pad-y)+'px'}
})
const box = computed(()=>{
  const [,x,y,w,h]=step.value, {w:width,h:height}=page.value
  return {left:x*100/width+'%',top:y*100/height+'%',width:w*100/width+'%',height:h*100/height+'%'}
})
</script>
<template>
<figure class="ker nsight">
 <div class="options">
  <button v-for="([title],i) in page.steps" :key="title" :aria-pressed="pos===i" @click="pos=i">{{title}}</button>
 </div>
 <a :href="page.src" class="photo" target="_blank" rel="noopener" title="打开原图">
  <img :src="page.src" :alt="page.alt" :width="page.w" :height="page.h" loading="lazy"/>
  <span :style="box"></span>
 </a>
 <div class="focus" :key="pos" tabindex="0" aria-label="标注区域原始大小，超出时可横向滚动"><div :style="detail"></div></div>
 <div class="answer" aria-live="polite">{{step[5]}}</div>
 <figcaption>NVIDIA {{tool==='systems'?'Nsight Systems · 行归约提交实验':'Nsight Compute · 首地址错开 4 B'}}。切换标签定位面板。下方按原尺寸显示标注区域，可横向滚动。点击截图可查看完整原图。</figcaption>
</figure>
</template>
<style scoped>
.focus{overflow-x:auto;margin-top:9px;border-radius:4px;background:var(--vp-c-bg-soft)}
.focus div{margin:0 auto;background-repeat:no-repeat}
.focus:focus-visible{outline:2px solid var(--ac)}
.photo{display:block;position:relative;cursor:zoom-in;border:1px solid var(--edge)}
.photo img{display:block;width:100%;height:auto;margin:0}
.photo span{display:block;position:absolute;outline:2px solid #ffad33;box-shadow:0 0 0 3px #622a00;border-radius:2px;pointer-events:none}
</style>
