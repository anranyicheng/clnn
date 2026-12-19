(in-package #:nn)

(defclass mse-loss (loss) ()
  (:documentation "均方误差: L = mean((pred - target)^2)"))

(defun make-mse-loss (&key reduction (name "mse"))
  (make-instance 'mse-loss
		 :reduction (or reduction :mean) :name name))

(defmethod compute-loss ((l mse-loss) predicted target)
  (let ((sq-diff (vt-square (vt-- predicted target))))
    (ecase (loss-reduction l)
      (:mean (vt-mean sq-diff))
      (:sum (vt-sum sq-diff))
      (:none sq-diff))))

(defmethod compute-loss-gradient ((l mse-loss) predicted target)
  "dL/dpred = 2 * (pred - target) / N"
  (let* ((diff (vt-- predicted target))
         (n (reduce #'* (vt-shape predicted))))
    (ecase (loss-reduction l)
      (:mean (vt-scale diff (/ 2.0d0 n)))
      (:sum (vt-scale diff 2.0d0))
      (:none (vt-scale diff 2.0d0)))))


(defclass bce-loss (loss)
  ((eps :initarg :eps
	:initform 1.0d-7
	:accessor bce-eps))
  (:documentation "二元交叉熵."))

(defun make-bce-loss (&key reduction eps (name "bce"))
  (make-instance 'bce-loss
		 :reduction (or reduction :mean)
		 :eps (or eps 1.0d-7) :name name))

(defmethod compute-loss ((l bce-loss) predicted target)
  (let* ((eps (bce-eps l))
         (p (vt-clip predicted eps (- 1.0d0 eps)))
         (loss (vt-scale
                (vt-+ (vt-* target (vt-log p))
                      (vt-* (vt-- 1.0d0 target)
                            (vt-log (vt-- 1.0d0 p))))
                -1.0d0)))
    (ecase (loss-reduction l)
      (:mean (vt-mean loss))
      (:sum (vt-sum loss))
      (:none loss))))

(defmethod compute-loss-gradient ((l bce-loss) predicted target)
  (let* ((eps (bce-eps l))
         (p (vt-clip predicted eps (- 1.0d0 eps)))
         (n (reduce #'* (vt-shape predicted)))
         (grad (vt-/ (vt-- p target)
                     (vt-* p (vt-- 1.0d0 p)))))
    (ecase (loss-reduction l)
      (:mean (vt-scale grad (/ 1.0d0 n)))
      (:sum grad)
      (:none grad))))

(defclass ce-loss (loss)
  ((label-smoothing :initarg :label-smoothing
		    :initform 0.0d0
		    :accessor ce-label-smoothing))
  (:documentation "多分类CE (NLL+LogSoftmax). PREDICTED: 未归一化logits; TARGET: 整数类别 (一维整数张量)."))

(defun make-ce-loss (&key reduction label-smoothing (name "ce"))
  (make-instance 'ce-loss
		 :reduction (or reduction :mean)
		 :label-smoothing (or label-smoothing 0.0d0)
		 :name name))

(defun %ce-check-logits (predicted loss-name)
  "校验 CE 的 logits 形状，返回 (values BATCH N-CLASSES)。
   约定与 PyTorch CrossEntropyLoss 的 (N, C) 用法一致：类别维必须是第 1 维。"
  (let ((shape (vt-shape predicted)))
    (unless (= (length shape) 2)
      (error "~a: PREDICTED 必须是 2D (batch, n-classes) logits，实际形状为 ~a。~
              序列任务请先把 (batch, seq, classes) reshape 成 (batch*seq, classes)。"
             loss-name shape))
    (destructuring-bind (batch n-classes) shape
      (when (or (not (plusp batch)) (not (plusp n-classes)))
        (error "~a: logits 形状 ~a 含空维度" loss-name shape))
      (values batch n-classes))))

(defun %ce-target (target batch n-classes smoothing &optional (dtype :float64))
  "把整数标签构造为 (batch, n-classes) 的目标分布，只分配一次 batch×n-classes。

   SMOOTHING = 0        -> one-hot
   SMOOTHING = s > 0    -> (1-s)·one-hot + s/n 的均匀分布
   DTYPE 跟随 logits：梯度 = softmax − target，两者 dtype 不一致时
   (VT-- PROBS TARGET) 会把 f32 的梯度整体提升成 f64（G-7）。

   历史实现用 (vt-eye n-classes) + vt-take 取 one-hot，每次调用都要分配
   n-classes×n-classes 的临时单位矩阵：4000 类时单次 122 MB、23 ms，
   50000 类时需要 20 GB，直接把整个训练进程 OOM。本实现为 O(batch×n-classes)。"
  (let* ((tshape (vt-shape target))
         (flat (if (= (length tshape) 1)
                   target
                   (vt-flatten target)))
         (n-total (vt-size flat)))
    ;; 标签形状契约（契约文档 §10.2）：ce-loss 的 logits 是 (B, C)，
    ;; 标签必须是长度为 B 的一维整数张量。历史实现把任意形状 FLATTEN 后
    ;; 只检查数量不足、不检查多余，于是 (B, 5) 标签会被静默截断前 B 个，
    ;; 多出的标签无声丢弃；这里要求形状严格为 (B,)。
    (unless (and (= (length tshape) 1) (= n-total batch))
      (error "ce-loss: 标签形状应为 (~a,)，实际为 ~a"
             batch tshape))
    ;; 标签 dtype 契约（契约文档 §10.2）：必须是整数。
    ;; 历史实现的失败点是 (coerce (vt-ref …) 'fixnum) —— 浮点标签报
    ;; "0.5d0 can't be converted to type FIXNUM"，布尔标签报
    ;; "T can't be converted to type FIXNUM"，复数标签报
    ;; "The value #C(1 0) is not of type REAL"：三处都在写了一半目标分布
    ;; 之后才炸，且文案不指向「标签」。
    (assert-index-dtype flat "ce-loss: 标签")
    ;; 先整体校验，避免写一半才报错
    (dotimes (i batch)
      (let ((idx (coerce (vt-ref flat i) 'fixnum)))
        (unless (<= 0 idx (1- n-classes))
          (error "ce-loss: 第 ~a 个标签 ~a 超出类别范围 [0, ~a)"
                 i idx (1- n-classes)))))
    (let* (;; LOGITS 已被 COMPUTE-LOSS 的 :AROUND 闸门规约到计算域，所以
           ;; DTYPE 恒为 :float64、ELEM-TYPE 恒为 DOUBLE-FLOAT。保留这条推导
           ;; （而不是硬写 double-float）是为了让「目标分布跟随 logits 的精度」
           ;; 这个不变量显式可见 —— 单一计算域下它退化为恒等，但语义由它承载。
           (dtype (value-float-dtype dtype))
           (elem-type (if (eq dtype :float32) 'single-float 'double-float))
           (smoothing (coerce smoothing 'double-float))
           (off (if (plusp smoothing)
                    (/ smoothing (coerce n-classes 'double-float))
                    0.0d0))
           ;; 目标分布 = (1-s)·one-hot + s/n 的均匀分布：
           ;;   非标签位置 = s/n；标签位置 = (1-s) + s/n
           ;; 先按 double 算常数再降到目标类型：s/n 在 f32 下直接算会掉位，
           ;; 而常数只算两个，多一步 coerce 不影响 O(batch×n-classes) 的分配。
           (on (coerce (+ (- 1.0d0 smoothing) off) elem-type))
           (off (coerce off elem-type))
           (data (make-array (* batch n-classes)
                             :element-type elem-type
                             :initial-element off)))
      (dotimes (i batch)
        (setf (aref data (+ (* i n-classes)
                            (coerce (vt-ref flat i) 'fixnum)))
              on))
      (vt-reshape (vt-from-array data :fast t) (list batch n-classes)))))

(defmethod compute-loss ((l ce-loss) predicted target)
  "predicted=logits (B,C); target=整数标签 (B,). 内部做log_softmax后取 -log p_{y_i}.
数值稳定通过 max-shift 实现（shifted ≤ 0 且 sum-exp ≥ 1），无需额外 eps。"
  (multiple-value-bind (batch n-classes)
      (%ce-check-logits predicted "ce-loss")
    (let* ((max-val (vt-amax predicted :axis 1 :keepdims t))
           (shifted (vt-- predicted max-val))
           (exp-s (vt-exp shifted))
           (sum-exp (vt-sum exp-s :axis 1 :keepdims t))
           (log-sum-exp (vt-log sum-exp))
           (log-probs (vt-- shifted log-sum-exp))
           (target-dist (%ce-target target batch n-classes
                                    (ce-label-smoothing l)
                                    (vt-dtype predicted)))
           (per-sample (vt-scale
                        (vt-sum (vt-* target-dist log-probs) :axis -1)
                        -1.0d0)))
      (ecase (loss-reduction l)
        (:mean (vt-mean per-sample))
        (:sum  (vt-sum per-sample))
        (:none per-sample)))))

(defmethod compute-loss-gradient ((l ce-loss) predicted target)
  "dL/dlogits = softmax(logits) - target_smoothed  (:mean 时除以 batch).
softmax = exp-s / sum-exp（无 eps），梯度每行和精确为 0，与 PyTorch 一致。"
  (multiple-value-bind (batch n-classes)
      (%ce-check-logits predicted "ce-loss-gradient")
    (let* ((max-val (vt-amax predicted :axis 1 :keepdims t))
           (shifted (vt-- predicted max-val))
           (exp-s (vt-exp shifted))
           (sum-exp (vt-sum exp-s :axis 1 :keepdims t))
           (probs (vt-/ exp-s sum-exp))
           (target-dist (%ce-target target batch n-classes
                                    (ce-label-smoothing l)
                                    (vt-dtype predicted)))
           (grad (vt-- probs target-dist)))
      (ecase (loss-reduction l)
        (:mean (vt-scale grad (/ 1.0d0 batch)))
        (:sum grad)
        (:none grad)))))

(defclass huber-loss (loss)
  ((delta :initarg :delta
	  :initform 1.0d0
	  :accessor huber-delta))
  (:documentation "Huber 损失."))

(defun make-huber-loss (&key delta reduction (name "huber"))
  (make-instance 'huber-loss
		 :delta (or delta 1.0d0)
		 :reduction (or reduction :mean) :name name))

(defmethod compute-loss ((l huber-loss) predicted target)
  (let* ((diff (vt-- predicted target))
         (abs-diff (vt-abs diff))
         (delta (huber-delta l))
         (loss (vt-map
                (lambda (ad)
                  (if (<= ad delta)
                      (* 0.5d0 ad ad)
                      (* delta (- ad (* 0.5d0 delta)))))
                abs-diff)))
    (ecase (loss-reduction l)
      (:mean (vt-mean loss))
      (:sum (vt-sum loss))
      (:none loss))))

(defmethod compute-loss-gradient ((l huber-loss) predicted target)
  (let* ((diff (vt-- predicted target))
         (delta (huber-delta l))
         (n (reduce #'* (vt-shape predicted)))
         (grad (vt-map
                (lambda (d)
                  (if (<= (abs d) delta)
                      d
                      (* delta (signum d))))
                diff)))
    (ecase (loss-reduction l)
      (:mean (vt-scale grad (/ 1.0d0 n)))
      (:sum grad)
      (:none grad))))


(defclass kl-divergence-loss (loss)
  ((eps :initarg :eps
	:initform 1.0d-7
	:accessor kl-eps))
  (:documentation "KL散度: KL(P||Q). 输入为 log Q."))

(defun make-kl-divergence-loss (&key reduction eps
                                  (name "kl-div"))
  (make-instance 'kl-divergence-loss
		 :reduction (or reduction :mean)
		 :eps (or eps 1.0d-7) :name name))

(defmethod compute-loss ((l kl-divergence-loss) predicted target)
  "KL(P||Q). PREDICTED 是 log Q（对数概率），TARGET 是 P（概率）。
   与 PyTorch KLDivLoss 语义一致：kl = P * (log P - log Q)。
   不做 exp(predicted) + clip —— predicted 本身就是 log Q，
   额外 exp/clip 会改变 KL 的定义（且 clip 上界会把梯度压成 0）。"
  (let* ((eps (kl-eps l))
         (p-clipped (vt-clip target eps (- 1.0d0 eps)))
         (kl (vt-- (vt-* target (vt-log p-clipped))
                   (vt-* target predicted))))
    (ecase (loss-reduction l)
      (:mean (vt-mean (vt-sum-axis kl -1)))
      (:sum (vt-sum (vt-sum-axis kl -1)))
      (:none (vt-sum-axis kl -1)))))

(defmethod compute-loss-gradient
    ((l kl-divergence-loss) predicted target)
  (let* ((grad (vt-scale target -1.0d0))
         (lead-shape (butlast (vt-shape predicted)))
         (n-lead (if lead-shape (reduce #'* lead-shape) 1)))
    (ecase (loss-reduction l)
      (:mean (vt-scale grad (/ 1.0d0 n-lead)))
      (:sum grad)
      (:none grad))))

(defclass cosine-similarity-loss (loss)
  ()
  (:documentation "余弦相似度: 1 - cos(x, y)"))

(defun make-cosine-similarity-loss (&key reduction
                                      (name "cosine"))
  (make-instance 'cosine-similarity-loss
		 :reduction (or reduction :mean) :name name))

(defmethod compute-loss
    ((l cosine-similarity-loss) predicted target)
  "L = reduction(1 - cos(p,t)), cos(p,t) = <p,t> / (|p| * |t| + eps).
   eps 只加在分母除法上做数值稳定（与 PyTorch cosine_similarity 一致），
   不加在 sqrt 里——否则梯度公式会变复杂、小模长下误差大。"
  (let* ((eps 1.0d-8)
         (dot (vt-sum-axis (vt-* predicted target) -1))
         (sq-p (vt-sum-axis (vt-square predicted) -1))
         (sq-t (vt-sum-axis (vt-square target) -1))
         (norm-p (vt-map #'sqrt sq-p))
         (norm-t (vt-map #'sqrt sq-t))
         ;; denom = |p| * |t| + eps，eps 做除法稳定（防除零）
         (denom (vt-+ (vt-* norm-p norm-t) eps))
         (cos-vec (vt-/ dot denom))
         (n (reduce #'* (vt-shape cos-vec))))
    (ecase (loss-reduction l)
      (:mean (vt-- 1.0d0 (vt-mean cos-vec)))
      (:sum  (vt-- (coerce n 'double-float) (vt-sum cos-vec)))
      (:none (vt-- 1.0d0 cos-vec)))))

(defmethod compute-loss-gradient
    ((l cosine-similarity-loss) predicted target)
  "梯度公式与前向严格一致：cos = dot / D, D = |p|*|t| + eps.
   dcos/dp_i = (t_i * D - dot * dD/dp_i) / D^2
   dD/dp_i = (p_i / |p|) * |t|    （因为 d|p|/dp_i = p_i/|p|，|t| 与 p 无关）
   dL/dp_i = -dcos/dp_i   （L = 1 - cos）
   mean reduction 再除以 batch。
   向量形状 (batch,D); norm 量 (batch,) 需 reshape 成 (batch,1) 广播."
  (let* ((shape (vt-shape predicted))
         (batch (first shape))
         (extra-dims (- (length shape) 1))
         (eps 1.0d-8)
         (dot (vt-sum-axis (vt-* predicted target) -1))
         (sq-p (vt-sum-axis (vt-square predicted) -1))
         (sq-t (vt-sum-axis (vt-square target) -1))
         (norm-p (vt-map #'sqrt sq-p))
         (norm-t (vt-map #'sqrt sq-t))
         (denom (vt-+ (vt-* norm-p norm-t) eps))
         (cos-vec (vt-/ dot denom))
	 (n-cos (reduce #'* (vt-shape cos-vec)))
         (b1 (append (list batch) (make-list extra-dims :initial-element 1)))
         (cos-r (vt-reshape cos-vec b1))
         (norm-p-r (vt-reshape norm-p b1))
         ;; 零向量保护：|p|=0 时 p/|p| 是 0/0。用 1 替换分母 0（此时分子
         ;; predicted 全为 0，商自然为 0），避免产生 NaN；其余位置逐位不变。
         (norm-p-safe-r
           (vt-map (lambda (v) (if (zerop v) 1.0d0 v)) norm-p-r))
         (norm-t-r (vt-reshape norm-t b1))
         (denom-r (vt-reshape denom b1))
         ;; term1: t_i / D
         (term1 (vt-/ target denom-r))
         ;; term2: (dot / D) * (p_i / |p|) * (|t| / D)
         ;;       = cos(p,t) * (p_i / |p|) * (|t| / D)
         (term2 (vt-* cos-r
                      (vt-/ predicted norm-p-safe-r)
                      (vt-/ norm-t-r denom-r)))
         (dcos (vt-- term1 term2))
         (grad (vt-scale dcos -1.0d0)))
    (ecase (loss-reduction l)
      (:mean (vt-scale grad (/ 1.0d0 n-cos)))
      (:sum grad)
      (:none grad))))

(defclass smooth-l1-loss (loss)
  ((beta :initarg :beta
	 :initform 1.0d0
	 :accessor smooth-l1-beta))
  (:documentation "Smooth L1 Loss."))

(defun make-smooth-l1-loss (&key beta reduction
                              (name "smooth-l1"))
  (make-instance 'smooth-l1-loss
		 :beta (or beta 1.0d0)
		 :reduction (or reduction :mean) :name name))

(defmethod compute-loss
    ((l smooth-l1-loss) predicted target)
  (let* ((diff (vt-- predicted target))
         (beta (smooth-l1-beta l))
         (abs-d (vt-abs diff))
         (loss (vt-map
                (lambda (ad)
                  (if (< ad beta)
                      (* 0.5d0 (/ (* ad ad) beta))
                      (- ad (* 0.5d0 beta))))
                abs-d)))
    (ecase (loss-reduction l)
      (:mean (vt-mean loss))
      (:sum (vt-sum loss))
      (:none loss))))

(defmethod compute-loss-gradient
    ((l smooth-l1-loss) predicted target)
  (let* ((diff (vt-- predicted target))
         (beta (smooth-l1-beta l))
         (n (reduce #'* (vt-shape predicted)))
         (grad (vt-map
                (lambda (d)
                  (if (< (abs d) beta)
                      (/ d beta)
                      (signum d)))
                diff)))
    (ecase (loss-reduction l)
      (:mean (vt-scale grad (/ 1.0d0 n)))
      (:sum grad)
      (:none grad))))
