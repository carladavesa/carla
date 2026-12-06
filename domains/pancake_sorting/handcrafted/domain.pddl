(define (domain pancake-sorting)
    (:requirements :typing :adl :action-costs)
    (:types pancake position)
    (:predicates
        (at ?t - pancake ?p - position)
        (lte ?p1 ?p2 - position)
        (swap ?f ?p ?pnext - position)
    )

    (:functions
        (total-cost) - number
    )

    (:action flip
        :parameters (?f - position)
        :precondition ()
        :effect (and
            (forall (?p ?pnext - position ?pc ?pcnext - pancake)
                (when (and
                    (lte ?p ?f)
                    (not (= ?p ?pnext))
                    (at ?t ?p)
                    (swap ?f ?p ?pnext)
                    (at ?tnext ?pnext))
                    (and
                        (not (at ?t ?p))
                        (at ?tnext ?p))))
            (increase (total-cost) 1)   
        )
    )
)