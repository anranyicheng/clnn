;;;; test-helper-alignment.lisp
;;;;
;;;; 辅助函数语义 ↔ 优化器/前向主路径 绑定校验。
;;;;
;;;; 目标：证明「外围设施」与真正执行数学的那条路径给出的是同一份事实：
;;;;   · PARAMS / GRADS 同构、形状配对；param-count 与 params 形状求和一致，
;;;;     :trainable-only 与实际被优化器更新的 owner 集合一致；
;;;;     flops-estimate 的 PARAMS 与 param-count 一致（含 rnn-sequence）；
;;;;   · collect-all-layers 覆盖所有层（含 rnn-sequence 的 cell、transformer
;;;;     的 dropout），set-model-training!/eval!/train! 对收集到的层全部生效；
;;;;   · zero-grad! 只清梯度槽、不动参数；clear-step-caches! 只清缓存、
;;;;     不动参数/梯度；build-model 后缓存全空且重复调用幂等；
;;;;   · compute-grad-norm / scale-all-grads! / clipped-gradient-update! 与
;;;;     手工对 grads 做同样操作后的优化器结果一致（容器不重复缩放）；
;;;;   · copy-network / save-model+load-model 往返后前向结果与源一致。
;;;;
;;;; 用法（需先加载系统）:
;;;;   sbcl --dynamic-space-size 4096 --non-interactive \
;;;;        --eval '(require :asdf)' --eval '(asdf:load-system :clnn)' \
;;;;        --load tests/test-helper-alignment.lisp

(in-package #:nn)

(defparameter *ha-pass* 0)
(defparameter *ha-fail* 0)

(defmacro ha-check (name form)
  `(handler-case
       (if ,form
           (progn (incf *ha-pass*) (format t "  [PASS] ~a~%" ,name))
           (progn (incf *ha-fail*) (format t "  [FAIL] ~a（返回 NIL）~%" ,name)))
     (error (e)
       (incf *ha-fail*)
       (format t "  [FAIL] ~a（错误：~a）~%" ,name e))))

(defun ha-md (a b)
  (cond
    ((and (null a) (null b)) 0.0d0)
    ((and (vt-p a) (vt-p b))
     (if (equal (vt-shape a) (vt-shape b))
         (vt-item (vt-amax (vt-abs (vt-- a b))))
         999.0d0))
    ((and (numberp a) (numberp b)) (abs (- a b)))
    (t 999.0d0)))

(defun tensor-size (x) (reduce #'* (vt-shape x)))

(defun params-sizes (layer &key trainable-only)
  (let ((sum 0))
    (dolist (p (params layer))
      (let ((owner (first p))
            (tensor (third p)))
        (when (and tensor
                   (or (not trainable-only)
                       (not (typep owner 'layer))
                       (layer-trainable-p owner)))
          (incf sum (tensor-size tensor)))))
    sum))

(defun params-snapshot (layer)
  (mapcar (lambda (p)
            (list (first p) (second p)
                  (and (third p) (vt-copy (third p)))))
          (params layer)))

(defun params-snapshot-diff (layer snap)
  (let ((cur (params layer)))
    (if (/= (length cur) (length snap))
        999.0d0
        (let ((m 0.0d0))
          (loop for p in cur for s in snap
                do (setf m (max m (ha-md (third p) (third s)))))
          m))))

(defun params-changed-p (layer snap &key owner-filter)
  "哪些参数相对 SNAP 发生了数值变化；返回 (values any-changed all-changed-owners)。"
  (let ((any nil) (owners '()) (cur (params layer)))
    (loop for p in cur for s in snap
          for owner = (first p)
          for before = (third s)
          for after = (third p)
          when (and (or (null owner-filter) (eq owner (funcall owner-filter)))
                    (or (null before) (null after)
                        (> (ha-md after before) 1d-12)))
            do (setf any t)
               (pushnew owner owners :test #'eq))
    (values any owners)))

(defun all-grad-slots-nil-p (component)
  (every (lambda (l)
           (every (lambda (slot)
                    (or (not (slot-boundp l slot))
                        (null (slot-value l slot))))
                  (grad-slots l)))
         (collect-all-layers component)))

(defun all-cache-slots-nil-p (component)
  (every (lambda (l)
           (every (lambda (slot)
                    (or (not (slot-boundp l slot))
                        (null (slot-value l slot))))
                  (cache-slots l)))
         (collect-all-layers component)))

(defun some-grads-nonnil-p (component)
  (some (lambda (g) (and (consp g) (vt-p (cdr g))))
        (grads component)))

(defun some-caches-nonnil-p (component)
  (some (lambda (l)
          (some (lambda (slot)
                  (and (slot-boundp l slot)
                       (slot-value l slot)))
                (cache-slots l)))
        (collect-all-layers component)))

;;; ---------------------------------------------------------------
;;; 模型用例表
;;; ---------------------------------------------------------------
(defun make-alignment-cases ()
  (let ((seq (make-sequential :name "cv-net")))
    (seq-add! seq (make-conv2d 2 '(3 3) :in-channels 1 :padding '(1 1)))
    (seq-add! seq (make-batch-norm 2))
    (seq-add! seq (make-max-pool2d '(2 2)))
    (seq-add! seq (make-layer-norm '(3 3)))
    (seq-add! seq (make-flatten))
    (seq-add! seq (make-dense 3 :in-dim 18))
    (list
     (list :name "sequential(cnn+bn+pool+ln+flatten+dense)"
           :model seq
           :input (vt-random-normal '(1 1 6 6))
           :input-shape '(1 1 6 6))
     (list :name "residual"
           :model (make-residual (make-dense 4 :in-dim 4 :activation :tanh))
           :input (vt-random-normal '(3 4))
           :input-shape '(3 4))
     (list :name "rnn-sequence"
           :model (make-rnn-sequence 5 4)
           :input (vt-random-normal '(2 3 5))
           :input-shape '(2 3 5))
     (list :name "lstm"
           :model (make-lstm 5 4)
           :input (vt-random-normal '(2 3 5))
           :input-shape '(2 3 5))
     (list :name "gru"
           :model (make-gru 5 4)
           :input (vt-random-normal '(2 3 5))
           :input-shape '(2 3 5))
     (list :name "rnn-cell"
           :model (make-rnn-cell 5 4)
           :input (vt-random-normal '(2 5))
           :input-shape '(2 5))
     (list :name "mha"
           :model (make-multi-head-attention 8 2)
           :input (let ((x (vt-random-normal '(2 3 8)))) (list x x x))
           :input-shape '(2 3 8))
     (list :name "transformer-block"
           :model (make-transformer-block 4 1 :ffn-dim 8)
           :input (vt-random-normal '(2 3 4))
           :input-shape '(2 3 4))
     (list :name "embedding"
           :model (make-embedding 6 4)
           :input (vt-from-sequence '(0 2 1) :dtype :int64)
           :input-shape nil))))

;;; ---------------------------------------------------------------
;;; 1. params/grads 同构 + param-count + flops-estimate 绑定
;;; ---------------------------------------------------------------
(defun test-alignment-params ()
  (format t "~%-- 1. params/grads/param-count/flops-estimate 对齐 --~%")
  (dolist (case (make-alignment-cases))
    (let ((name (getf case :name))
          (model (getf case :model))
          (x (getf case :input))
          (input-shape (getf case :input-shape)))
      (handler-case
          (progn
            (build-model model x)
            (let* ((y (forward model x))
                   (g (vt-random-normal (vt-shape y))))
              (backward model g))
            ;; params/grads 长度、名称、形状严格对应
            (let* ((ps (params model))
                   (gs (grads model)))
              (ha-check (format nil "~a: params/grads 长度一致" name)
                        (= (length ps) (length gs)))
              (ha-check (format nil "~a: params/grads 名称一致" name)
                        (every (lambda (p g) (equal (second p) (car g)))
                               ps gs))
              (ha-check (format nil "~a: 所有参数梯度形状与参数一致" name)
                        (every (lambda (p g)
                                 (or (null (third p))
                                     (and (vt-p (cdr g))
                                          (equal (vt-shape (third p))
                                                 (vt-shape (cdr g))))))
                               ps gs)))
            ;; param-count 与每个参数的形状求和一致
            (ha-check (format nil "~a: param-count == sum(param shapes)" name)
                      (and (= (param-count model) (params-sizes model))
                           (= (param-count model :trainable-only t)
                              (params-sizes model :trainable-only t))))
            ;; flops-estimate 的 PARAMS 与 param-count 绑定
            (multiple-value-bind (macs pars)
                (flops-estimate model input-shape)
              (declare (ignore macs))
              (ha-check (format nil "~a: flops-estimate params == param-count" name)
                        (= pars (param-count model))))
            ;; 冻结所有 owner 后 trainable-only 参数统计为 0，且 optimizer 不变参数
            (let ((frozen (copy-network model)))
              (dolist (o (remove-duplicates (mapcar #'first (params frozen))))
                (setf (layer-trainable-p o) nil))
              (ha-check (format nil "~a: 冻结后 trainable-only 参数统计为 0" name)
                        (zerop (param-count frozen :trainable-only t)))
              (let* ((snap (params-snapshot frozen))
                     (yf (forward frozen x))
                     (gf (vt-random-normal (vt-shape yf))))
                (backward frozen gf)
                (update! frozen (make-sgd :lr 0.5d0))
                (ha-check (format nil "~a: 冻结后 optimizer 不改任何参数" name)
                          (zerop (params-snapshot-diff frozen snap))))))
        (error (e)
          (incf *ha-fail*)
          (format t "  [FAIL] ~a 参数对齐抛错 ~a~%" name e))))))

;;; ---------------------------------------------------------------
;;; 2. collect-all-layers / training / caches / zero-grad / build-model
;;; ---------------------------------------------------------------
(defun test-alignment-lifecycle ()
  (format t "~%-- 2. 收集/训练态/缓存/梯度清理/build-model 绑定 --~%")
  ;; collect-all-layers 结构与 OWNER 覆盖
  (let* ((tb (make-transformer-block 4 1 :ffn-dim 8))
         (all (collect-all-layers tb)))
    (ha-check "collect-all-layers(transformer) 含自身+mha+ffn1/2+ln1/2+drop1/2（8 层）"
              (= (length all) 8))
    (ha-check "collect-all-layers(transformer) 含全部 param owner"
              (every (lambda (p) (member (first p) all :test #'eq))
                     (params tb))))
  (let* ((r (make-rnn-sequence 5 4))
         (all (collect-all-layers r)))
    (ha-check "collect-all-layers(rnn-sequence) 含自身与 cell（2 层）"
              (and (= (length all) 2)
                   (member (rnn-seq-cell r) all :test #'eq)))
    (ha-check "collect-all-layers(rnn-seq) 覆盖 cell 这个 param owner"
              (every (lambda (p) (member (first p) all :test #'eq))
                     (params r))))

  ;; 每个模型：训练态设置、build-model 缓存清空/幂等、zero-grad/cache 语义
  (dolist (case (make-alignment-cases))
    (let ((name (getf case :name))
          (model (getf case :model))
          (x (getf case :input)))
      (handler-case
          (progn
            (build-model model x)
            ;; build-model 后缓存槽全部为 NIL、参数已初始化
            (ha-check (format nil "~a: build-model 后缓存槽全空" name)
                      (all-cache-slots-nil-p model))
            (let ((p1 (params-snapshot model))
                  (count1 (param-count model)))
              ;; 重复 build 幂等
              (build-model model x)
              (ha-check (format nil "~a: 重复 build-model 幂等（参数不变）" name)
                        (and (zerop (params-snapshot-diff model p1))
                             (= count1 (param-count model))
                             (all-cache-slots-nil-p model))))
            ;; eval!/train! 返回模型本身，并作用到 collect-all-layers 的每一层
            (ha-check (format nil "~a: eval! 返回 model 并设所有层为推理态" name)
                      (and (eq (eval! model) model)
                           (every (lambda (l) (null (training-p l)))
                                  (collect-all-layers model))))
            (ha-check (format nil "~a: train! 返回 model 并设所有层为训练态" name)
                      (and (eq (train! model) model)
                           (every (lambda (l) (training-p l))
                                  (collect-all-layers model))))
            ;; forward/backward 后缓存与梯度非空
            (let* ((y (forward model x))
                   (g (vt-random-normal (vt-shape y))))
              (backward model g)
              (ha-check (format nil "~a: backward 后有梯度" name)
                        (some-grads-nonnil-p model))
              ;; zero-grad! 只清梯度，参数不变
              (let ((p0 (params-snapshot model)))
                (zero-grad! model)
                (ha-check (format nil "~a: zero-grad! 清空全部梯度槽" name)
                          (all-grad-slots-nil-p model))
                (ha-check (format nil "~a: zero-grad! 不改参数" name)
                          (zerop (params-snapshot-diff model p0))))
              ;; clear-step-caches! 只清缓存，参数/梯度不变
              (let ((p0 (params-snapshot model))
                    (g0 (some-grads-nonnil-p model)))
                (clear-step-caches! model)
                (ha-check (format nil "~a: clear-step-caches! 清空缓存槽" name)
                          (all-cache-slots-nil-p model))
                (ha-check (format nil "~a: clear-step-caches! 不清梯度/参数" name)
                          (and (eq g0 (some-grads-nonnil-p model))
                               (zerop (params-snapshot-diff model p0))))))
            ;; set-model-training! 对复合容器全部层生效
            (set-model-training! model nil)
            (ha-check (format nil "~a: set-model-training! nil 对全部层生效" name)
                      (every (lambda (l) (null (training-p l)))
                             (collect-all-layers model)))
            (set-model-training! model t))
        (error (e)
          (incf *ha-fail*)
          (format t "  [FAIL] ~a 生命周期抛错 ~a~%" name e))))))

;;; ---------------------------------------------------------------
;;; 3. grad norm / scale-all-grads! / clipped-gradient-update!
;;; ---------------------------------------------------------------
(defun snapshot-grads-flat (model)
  (mapcar (lambda (g)
            (when (and (consp g) (cdr g)) (vt-copy (cdr g))))
          (grads model)))

(defun test-alignment-grad-ops ()
  (format t "~%-- 3. compute-grad-norm / scale-all-grads!/clipped-gradient-update! --~%")
  (let* ((m (make-sequential :name "gradops"))
         (d1 (make-dense 4 :in-dim 3 :activation :tanh))
         (res (make-residual (make-dense 4 :in-dim 4 :activation :relu)))
         (d2 (make-dense 2 :in-dim 4 :activation :none)))
    (seq-add! m d1) (seq-add! m res) (seq-add! m d2)
    (let ((x (vt-random-normal '(3 3))))
      (build-model m x)
      (let* ((y (forward m x))
             (g (vt-random-normal (vt-shape y))))
        (backward m g)
        ;; compute-grad-norm 与手工 sqrt(sum g^2) 一致
        (let ((sq 0.0d0))
          (dolist (p (grads m))
            (when (and (consp p) (cdr p))
              (incf sq (vt-item (vt-sum (vt-square (cdr p)))))))
          (let ((manual (sqrt sq)))
            (ha-check "compute-grad-norm == 手工 grads L2 范数"
                      (< (abs (- (compute-grad-norm m) manual))
                         (* 1d-10 (max 1.0d0 manual))))))
        ;; scale-all-grads! 对每个梯度恰好缩放一次（容器不重复缩放）
        (let ((before (snapshot-grads-flat m)))
          (scale-all-grads! m 2.0d0)
          (let ((after (snapshot-grads-flat m))
                (ok t))
            (loop for b in before for a in after
                  when (and b a)
                    do (unless (< (ha-md a (vt-scale b 2.0d0)) 1d-12)
                         (setf ok nil)))
            (ha-check "scale-all-grads! 容器递归恰好缩放一次" ok)))
        ;; clipped-gradient-update! 与手工先缩放 grads 再 update! 等价
        (let* ((m2 (copy-network m))
               (opt1 (make-sgd :lr 0.1d0))
               (opt2 (make-sgd :lr 0.1d0))
               (x1 (vt-random-normal '(3 3)))
               (g1 (vt-random-normal '(3 2))))
          (build-model m x1)
          (build-model m2 x1)
          (forward m x1) (forward m2 x1)
          (backward m g1) (backward m2 g1)
          (let* ((n1 (compute-grad-norm m))
                 (thr (* 0.5d0 n1)))
            ;; 路径 A：clipped-gradient-update!
            (clipped-gradient-update! m opt1 thr)
            ;; 路径 B：手工按同一系数缩放梯度再 update!
            (scale-all-grads! m2 (/ thr n1))
            (update! m2 opt2)
            (let ((ok t))
              (loop for p1 in (params m) for p2 in (params m2)
                    when (and (third p1) (third p2))
                      do (unless (< (ha-md (third p1) (third p2)) 1d-12)
                           (setf ok nil)))
              (ha-check "clipped-gradient-update! == scale grads + update!"
                        ok))))
        ;; 不超阈值时不缩放（与直接 update! 等价）
        (let* ((m3 (copy-network m))
               (m4 (copy-network m))
               (opt1 (make-sgd :lr 0.1d0))
               (opt2 (make-sgd :lr 0.1d0))
               (x1 (vt-random-normal '(3 3)))
               (g1 (vt-random-normal '(3 2))))
          (build-model m3 x1)
          (build-model m4 x1)
          (forward m3 x1) (forward m4 x1)
          (backward m3 g1) (backward m4 g1)
          (let ((thr (* 10.0d0 (max 1d-12 (compute-grad-norm m3)))))
            (clipped-gradient-update! m3 opt1 thr)
            (update! m4 opt2)
            (let ((ok t))
              (loop for p1 in (params m3) for p2 in (params m4)
                    when (and (third p1) (third p2))
                      do (unless (< (ha-md (third p1) (third p2)) 1d-12)
                           (setf ok nil)))
              (ha-check "clipped-gradient-update! 未超阈值时等价 update!"
                        ok))))))))

;;; ---------------------------------------------------------------
;;; 4. copy-network / save-model+load-model 往返绑定前向
;;; ---------------------------------------------------------------
(defun test-alignment-roundtrip ()
  (format t "~%-- 4. copy-network / save-model+load-model 往返 --~%")
  ;; copy-network 对复合模型（含 BN 训练后统计与 dropout）：
  ;; 训练态（同 seed）/推理态输出一致、param-count 一致、collect 层数一致
  (let* ((m (make-sequential :name "rt-net"))
         (_1 (seq-add! m (make-dense 6 :in-dim 4 :activation :tanh :name "d1")))
         (_2 (seq-add! m (make-batch-norm 6 :name "bn")))
         (_3 (seq-add! m (make-dropout 0.3d0 :name "drop")))
         (_4 (seq-add! m (make-dense 3 :in-dim 6 :activation :none :name "d2")))
         (x (vt-random-normal '(5 4))))
    (declare (ignore _1 _2 _3 _4))
    (build-model m x)
    ;; 训练几步让 BN running 统计量落到非初值
    (dotimes (i 3)
      (let* ((y (forward m x))
             (g (vt-random-normal (vt-shape y))))
        (backward m g)
        (update! m (make-sgd :lr 0.05d0))))
    (let ((c (copy-network m)))
      (ha-check "copy-network 复合模型 param-count 一致"
                (= (param-count m) (param-count c)))
      (ha-check "copy-network 复合模型 collect 层数一致"
                (= (length (collect-all-layers m))
                   (length (collect-all-layers c))))
      (ha-check "copy-network 复合模型 eval 输出一致"
                (< (ha-md (with-training nil (forward m x))
                          (with-training nil (forward c x)))
                   1d-12))
      (ha-check "copy-network 复合模型 train（同 seed）输出一致"
                (let ((y1 (let ((*random-state* (sb-ext:seed-random-state 55)))
                            (with-training t (forward m x))))
                      (y2 (let ((*random-state* (sb-ext:seed-random-state 55)))
                            (with-training t (forward c x)))))
                  (< (ha-md y1 y2) 1d-12)))
      (ha-check "copy-network 复制 BN running 统计量（数值一致）"
                (< (ha-md (bn-running-mean (find-if (lambda (l) (typep l 'batch-norm))
                                                    (collect-all-layers m)))
                          (bn-running-mean (find-if (lambda (l) (typep l 'batch-norm))
                                                    (collect-all-layers c))))
                   1d-12)))

    ;; save/load 往返：参数、结构、eval 输出一致；加载后自动切推理态
    (let ((path "/tmp/clnn-helper-alignment-model.sexp"))
      (unwind-protect
           (progn
             (save-model m path)
             (let ((loaded (load-model path)))
               (ha-check "load-model 后 param-count 一致"
                         (= (param-count m) (param-count loaded)))
               (ha-check "load-model 后 eval 输出一致"
                         (< (ha-md (with-training nil (forward m x))
                                   (forward loaded x))
                            1d-12))
               (ha-check "load-model 自动切到推理态"
                         (every (lambda (l) (null (training-p l)))
                                (collect-all-layers loaded)))
               (ha-check "load-model 后各层独立（非源层共享）"
                         (every (lambda (a b) (not (eq a b)))
                                (collect-all-layers m)
                                (collect-all-layers loaded)))))
        (ignore-errors (delete-file path))))))

;;; ---------------------------------------------------------------
(format t "~%~%===== 辅助函数 ↔ 主路径绑定校验 =====~%")
(test-alignment-params)
(test-alignment-lifecycle)
(test-alignment-grad-ops)
(test-alignment-roundtrip)

(format t "~%绑定校验: ~d PASS, ~d FAIL~%" *ha-pass* *ha-fail*)
#+sbcl (when (plusp *ha-fail*) (sb-ext:exit :code 1))
