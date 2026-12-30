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
            pluz += (np.pow(np.e,i-great))
            ans.append((np.pow(np.e,i-great)))
        for i in range(0,len(ans)):
            ans.append(ans.pop(0)/pluz)
        return np.round(ans,4)

