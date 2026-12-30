import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        pluz = 0
        ans = []
        great = np.max(z)
        for i in z:
            temp = np.exp(i-great)
            pluz += (temp)
            ans.append(temp)
        for i in range(0,len(ans)):
            anis = [val/pluz for val in ans]
        return np.round(anis,4)

