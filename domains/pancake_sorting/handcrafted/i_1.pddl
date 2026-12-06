;; 4,5,3,2,1

(define (problem n5-1)
  (:domain pancake-sorting)
  (:objects
    p0 - position
    p1 - position
    p2 - position
    p3 - position
    p4 - position
    pc1 - pancake
    pc2 - pancake
    pc3 - pancake
    pc4 - pancake
    pc5 - pancake
  )
  (:init
    (at pc4 p0) 
    (at pc5 p1) 
    (at pc3 p2) 
    (at pc2 p3) 
    (at pc1 p4)
    (swap p1 p0 p1)
    (swap p1 p1 p0)
    (swap p2 p0 p2)
    (swap p2 p2 p0)
    (swap p3 p0 p3)
    (swap p3 p1 p2)
    (swap p3 p2 p1)
    (swap p3 p3 p0)
    (swap p4 p0 p4)
    (swap p4 p1 p3)
    (swap p4 p3 p1)
    (swap p4 p4 p0)
    (lte p0 p0)
    (lte p0 p1)
    (lte p0 p2)
    (lte p0 p3)
    (lte p0 p4)
    (lte p1 p1)
    (lte p1 p2)
    (lte p1 p3)
    (lte p1 p4)
    (lte p2 p2)
    (lte p2 p3)
    (lte p2 p4)
    (lte p3 p3)
    (lte p3 p4)
    (lte p4 p4)
    (= (total-cost) 0)
  )
  (:goal 
    (and (at pc1 p0) 
    (at pc2 p1) 
    (at pc3 p2) 
    (at pc4 p3) 
    (at pc5 p4))
  )
  (:metric minimize (total-cost))
)