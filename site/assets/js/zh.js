/* The Chinese of the texts that assets/js/site.js writes itself; the texts of the page are in tools/site_zh.txt. */
window.PYFE4AI_TEXT = {
  "Theme: {v}": "配色：{v}", "system": "跟随系统", "light": "浅色", "dark": "深色", "Play": "播放", "Pause": "暂停", "Copy": "复制", "Copied": "已复制",
  "stays closed": "仍是密文", "no match": "不匹配", "combine": "合并", "Partial result": "中间结果", "one more needed": "还差一份",
  "reviewed": "已审查", "experimental": "实验性", "unreviewed": "未审查", "known-insecure": "已知不安全", "refused under standard": "standard 下拒绝使用",

  /* who and what is on the stage */
  "Hospital A": "医院 A", "Hospital B": "医院 B", "Hospital C": "医院 C", "Server 1": "服务器 1", "Server 2": "服务器 2", "Server 3": "服务器 3",
  "Patient record": "病历", "Features": "特征", "bank": "银行", "clinic": "诊所", "class 1": "类别 1", "Pairing": "配对",
  "Who can read it": "谁能看", "a doctor<br>in oncology or imaging": "医生，<br>在肿瘤科或影像科", "any key holder": "拿到钥匙的人",
  "The key carries": "钥匙里写着", "The key is for": "钥匙发给", "no attributes": "没有属性", "no name": "没有名字",
  "doctor": "医生", "oncology": "肿瘤科", "imaging": "影像科", "orthopaedics": "骨科",
  "Key authority": "授权方", "Authority A": "授权方 A", "Authority B": "授权方 B", "Authority C": "授权方 C",
  "holds a part": "保管一段钥匙", "uses its part": "用自己那段解密", "issues the key": "签发钥匙", "has not agreed": "还没同意", "adds its share": "交出自己那份",
  "for “{a}”": "负责“{a}”", "issues “{a}”": "签发“{a}”",

  /* the first screen */
  "Every hospital encrypts its own gradient.": "每家医院先加密自己的梯度。",
  "The authority issues a key for one function, the sum.": "授权方签发一把钥匙，只对应一个函数：求和。",
  "The key opens the sum. No single hospital's gradient is opened.": "钥匙只打开总和，打不开任何一家医院的梯度。",
  "Any key holder": "拿到钥匙的人", "One key authority": "一个授权方", "The sum of three gradients": "三份梯度之和",
  "Three servers each hold a part of the key.": "三台服务器各保管一段钥匙。",
  "One partial result is not enough.": "只有一份中间结果，还不够。",
  "Two partial results give the sum. The parts of the key stay on the servers.": "两份中间结果合起来就是总和，各段钥匙始终留在服务器上。",
  "Whoever combines the results": "合并结果的一方", "Any two of three servers": "三台服务器中任意两台",
  "The record is encrypted, together with who can read the result.": "先加密病历，并写明谁能看结果。",
  "The key of a doctor in orthopaedics tries first.": "先用骨科医生的钥匙试一次。",
  "The wrong department: no match, and nothing opens.": "科室不符：对不上，什么也打不开。",
  "A doctor in imaging: the key matches, and one score opens.": "换成影像科医生：对上了，评分打开。",
  "A doctor in oncology or imaging": "肿瘤科或影像科的医生", "The score of one model": "一个模型的评分",
  "The owner encrypts the features.": "数据方先加密特征。", "The authority issues a key for a small circuit.": "授权方为一个小型电路签发钥匙。",
  "The key opens the class. The scores and the features stay closed.": "钥匙只打开类别，看不到分数，也看不到特征。", "The output of a small circuit": "小型电路的输出",

  /* the three questions */
  "Opens the sum. Each hospital's gradient stays closed.": "打开的是总和，每家医院的梯度仍是密文。",
  "Opens the score. The record stays closed.": "打开的是评分，病历仍是密文。",
  "Opens one score from pairs of features. The features stay closed.": "把特征两两组合，算出一个评分；特征仍是密文。",
  "Opens the class. The scores and the features stay closed.": "打开的是类别，看不到分数，也看不到特征。",
  "No condition: whoever holds the key can read the result.": "不设条件：谁拿到钥匙，谁就能看结果。",
  "A doctor, but in orthopaedics: no match, and nothing opens.": "是医生，但在骨科：对不上，什么也打不开。",
  "A doctor in imaging satisfies the policy: the score opens.": "影像科医生满足策略，评分打开。",
  "The two names differ: no match, and nothing opens.": "两个名字不同：对不上，什么也打不开。",
  "The two names match: the score opens.": "两个名字相同，评分打开。",
  "One party is enough: the authority issued this key, and could issue any other.": "一方就够了：这把钥匙由授权方签发，它也能签发任何别的钥匙。",
  "Server 1 alone gives one partial result: not enough.": "只有服务器 1：只得到一份中间结果，还不够。",
  "Any two partial results give the sum. Server 2 can stay offline.": "任意两份中间结果合起来就是总和，服务器 2 可以不在线。",
  "Hospital C has not agreed: there is no key.": "医院 C 还没同意，所以没有钥匙。",
  "All three hospitals added a share: the key opens the sum.": "三家医院各出一份，合成钥匙，打开总和。",
  "“Doctor” alone does not satisfy the policy.": "只有“医生”这一项，不满足策略。",
  "“Doctor” and “imaging” satisfy the policy: the score opens.": "“医生”加“影像科”满足策略，评分打开。",

  /* one round */
  "share": "份额", "partial": "中间结果", "keys": "密钥",

  /* the finder and the table */
  "{n} scheme fits": "{n} 个方案符合", "{n} schemes fit": "{n} 个方案符合", "None of the {n} schemes here passes the filter": "这里的 {n} 个方案都不符合筛选条件",
  "Copy the id {id}": "复制 id {id}", "Show all {n}": "显示全部 {n} 个", 
  "stable tier": "稳定层", "experimental tier": "实验层", "known-insecure tier": "已知不安全层",
  "stable, experimental: distributed_keygen tier": "稳定层，distributed_keygen 为实验性", "stable, experimental: ml_servers tier": "稳定层，ml_servers 为实验性",
  "stable, experimental: ndarray_layout=\"packed\" tier": "稳定层，ndarray_layout=\"packed\" 为实验性",
  "mcfe schemes take one label per round; mife schemes have no labels and are for one-shot inputs.": "mcfe 方案每轮用一个标签；mife 方案没有标签，适合一次性的输入。",
  "For sife/cp_ab_pairing and sife/kp_ab_pairing_adaptive, t of s key servers can issue the key instead of one authority (experimental).": "sife/cp_ab_pairing 和 sife/kp_ab_pairing_adaptive 可以改由 s 台密钥服务器中的 t 台来签发钥匙，不必靠一个授权方（实验性）。",
  "For small models: about a megabyte per key slot for a logistic regression over 100 features with bcfe/gc_ristretto255.": "适合小模型：用 bcfe/gc_ristretto255 做 100 个特征的逻辑回归，每个钥匙槽约 1 MB。",
  "Known-insecure schemes are for experiments only.": "已知不安全的方案只供实验。"
};
