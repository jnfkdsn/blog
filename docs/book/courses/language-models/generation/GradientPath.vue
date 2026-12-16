<script setup>
import {ref} from 'vue'
const cut=ref(false)
</script>
<template>
  <figure class="lm-fig gradient-path">
    <div class="choices">
      <button type="button" :aria-pressed="!cut" @click="cut=false">保留跨块梯度</button>
      <button type="button" :aria-pressed="cut" @click="cut=true">截断跨块梯度</button>
    </div>
    <div class="band">
      <div class="forward"><b>始甲</b><span>→　KV　→</span><b>乙甲</b></div>
      <div class="back" :class="{cut}">{{cut?'前缀　×　KV　←　损失':'前缀　←　KV　←　损失'}}</div>
    </div>
    <div class="summary" aria-live="polite">
      <div>平均损失 <b>3.713997</b></div>
      <div class="line"><span>固定历史时的梯度</span><b>−0.03813</b></div>
      <div class="line"><span>沿历史返回的贡献</span><b>{{cut?'切断':'＋0.54685'}}</b></div>
      <div class="meter"><span :class="{negative:cut}" :style="{width:cut?'3.18%':'42.39%'}"></span></div>
      <div class="ticks"><span>−0.6</span><span>0</span><span>0.6</span></div>
      <div class="answer">总梯度 {{cut?'−0.03813':'＋0.50872'}}，下降一步会{{cut?'增大':'减小'}}这个参数。</div>
    </div>
    <figcaption>下排箭头表示反向传播。横条从零点画到同一参数的总梯度。切换时，传给后半段的键和值保持不变。</figcaption>
  </figure>
</template>
<style src="../transformer/figures.css"></style>
<style scoped>
.forward,.line,.ticks{display:flex;align-items:center;justify-content:space-between;gap:4px}
.forward b{color:var(--blue);background:var(--wash);padding:4px 10px;border-radius:6px}
.back{text-align:center;margin-top:9px;color:var(--teal);font-size:13px}
.back.cut{color:var(--amber)}
.summary{padding-top:.55em}
.line{padding-top:.25em}
.meter{position:relative;background:var(--panel);border-radius:5px;margin-top:14px;height:16px}
.meter:before{content:'';position:absolute;left:50%;border-left:1px solid var(--ink);height:22px;top:-3px}
.meter span{display:block;position:absolute;left:50%;height:100%;background:var(--teal)}
.meter .negative{left:auto;right:50%;background:var(--amber)}
.ticks{font-size:12px;margin-top:2px;color:var(--quiet)}
</style>
